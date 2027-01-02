/**
 * Antigravity ACP 额度到期自动等待刷新与无感续跑回归测试。
 *
 * 覆盖：
 * - 候选失败分类、已耗尽桶识别（含 protobuf3 零值省略）与模型组作用域匹配；
 * - 等待上限/过期时间戳/无重置时间/多日周限额 fail-closed 护栏；
 * - `llm/retry` / `llm/retry-started` 事件契约、取消中断、切号唤醒、非活跃账号噪音隔离与配置热关；
 * - 同一步防死循环次数上限、插件卸载 `dispose()` 排空、共享 `QuotaStore.subscribeUpdated`；
 * - 真实 `AntigravityAcpAdapter` + `SessionStore` 复用会话触发 QUOTA 后的游标重置与冷重放无感续跑（含空闲回收后仅磁盘映射场景）。
 */
import type { LlmFailure, StreamChunk } from '@deepseek-ai/dsh-llm'
import { createAssistantMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import { afterEach, describe, expect, it } from 'vitest'
import type { AgentLinkHandlers } from '../src/protocol/agent-link.js'
import { QuotaStore } from '../src/remote/quota-store.js'
import { AGY_PROVIDER_ID, AntigravityAcpAdapter } from '../src/session/adapter.js'
import { CatalogStore } from '../src/session/catalog-store.js'
import {
  createAntigravityQuotaRetryHandler,
  DEFAULT_QUOTA_RETRY_MAX_WAIT_MS,
  DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS,
  isQuotaBucketExhausted,
  isQuotaRetryCandidateFailure,
  type QuotaRetryRequestFinishPayload,
  type QuotaRetryScheduledEvent,
  type QuotaRetryStartedEvent,
  resolveShortQuotaResetDelay,
} from '../src/session/quota-retry.js'
import { createFileSessionStore } from '../src/session/session-store.js'
import { AGY_TURN_ERROR } from '../src/session/upstream-errors.js'
import type { QuotaBucket, QuotaSnapshot } from '../src/shared/rpc-contract.js'
import {
  configOptionsFor,
  createMockAgentLink,
  createTempDirTracker,
  type GenerateOptions,
} from './helpers/session-fixtures.js'

const tempDirs = createTempDirTracker()
afterEach(() => {
  tempDirs.cleanup()
})

const BASE_NOW = Date.parse('2027-01-03T02:00:00Z')

function isoAfter(ms: number): string {
  return new Date(BASE_NOW + ms).toISOString()
}

function makeSnapshot(groups: QuotaSnapshot['groups'], overrides: Partial<QuotaSnapshot> = {}): QuotaSnapshot {
  return {
    status: 'ok',
    updatedAt: new Date(BASE_NOW).toISOString(),
    groups,
    ...overrides,
  }
}

function makeTwoGroupSnapshot(geminiBuckets: QuotaBucket[], claudeBuckets: QuotaBucket[]): QuotaSnapshot {
  return makeSnapshot([
    {
      id: 'gemini',
      name: 'Gemini Models',
      description: 'Models within this group: Gemini Neon, Orchestrator (Neon)',
      buckets: geminiBuckets,
    },
    {
      id: 'claude-gpt',
      name: 'Claude and GPT models',
      description: 'Models within this group: Claude Opus 5.5, Claude Sonnet 5.5',
      buckets: claudeBuckets,
    },
  ])
}

interface RecordedSessionEvent {
  readonly type: 'llm/retry' | 'llm/retry-started'
  readonly data: QuotaRetryScheduledEvent | QuotaRetryStartedEvent
}

function createFakePayload(overrides: Partial<QuotaRetryRequestFinishPayload> = {}): {
  payload: QuotaRetryRequestFinishPayload
  events: RecordedSessionEvent[]
  controller: AbortController
} {
  const events: RecordedSessionEvent[] = []
  const controller = new AbortController()
  const payload: QuotaRetryRequestFinishPayload = {
    agent: {
      session: {
        id: 'dsh-sess-1',
        append(type, data) {
          events.push({ type, data })
        },
      },
    },
    turn: 2,
    step: 1,
    config: {
      provider: AGY_PROVIDER_ID,
      model: 'gemini-4-neon',
    },
    reason: {
      kind: 'error',
      failure: {
        code: AGY_TURN_ERROR.QUOTA,
        status: 429,
        message: '5-hour usage limit reached',
      },
    },
    signal: controller.signal,
    ...overrides,
  }
  return { payload, events, controller }
}

describe('antigravity quota auto-wait and seamless retry', () => {
  it('classifies only QUOTA, RATE_LIMIT, and HTTP 429 upstream error notices as candidates', () => {
    expect(isQuotaRetryCandidateFailure({ code: AGY_TURN_ERROR.QUOTA, message: 'limit' })).toBe(true)
    expect(isQuotaRetryCandidateFailure({ code: 'RATE_LIMIT', message: 'busy' })).toBe(true)
    expect(
      isQuotaRetryCandidateFailure({ code: AGY_TURN_ERROR.UPSTREAM_ERROR_NOTICE, status: 429, message: '429' }),
    ).toBe(true)
    expect(
      isQuotaRetryCandidateFailure({ code: AGY_TURN_ERROR.UPSTREAM_ERROR_NOTICE, message: 'Verification Required' }),
    ).toBe(false)
    expect(
      isQuotaRetryCandidateFailure({ code: AGY_TURN_ERROR.UPSTREAM_ERROR_NOTICE, status: 503, message: 'overloaded' }),
    ).toBe(false)
    expect(isQuotaRetryCandidateFailure({ code: AGY_TURN_ERROR.ABORTED, message: 'cancelled' })).toBe(false)
    expect(isQuotaRetryCandidateFailure({ code: 'TRANSPORT', message: 'reset' })).toBe(false)
    expect(isQuotaRetryCandidateFailure(undefined)).toBe(false)
  })

  it('detects exhausted buckets including proto3 zero-omission and ignores disabled buckets', () => {
    expect(isQuotaBucketExhausted({ name: '5h', remainingFraction: 0, disabled: false })).toBe(true)
    expect(isQuotaBucketExhausted({ name: '5h', remainingFraction: 0.0005, disabled: false })).toBe(true)
    expect(isQuotaBucketExhausted({ name: '5h', remainingFraction: 0.25, disabled: false })).toBe(false)
    expect(isQuotaBucketExhausted({ name: '5h', remainingPct: 0, disabled: false })).toBe(true)
    expect(isQuotaBucketExhausted({ name: '5h', remainingPct: 50, disabled: false })).toBe(false)
    expect(isQuotaBucketExhausted({ name: 'daily', remainingAmount: 0, disabled: false })).toBe(true)
    expect(isQuotaBucketExhausted({ name: 'daily', remainingAmount: 3, disabled: false })).toBe(false)
    // Proto3 omits zero-valued float fields while preserving resetTime
    expect(isQuotaBucketExhausted({ name: '5h', resetTime: isoAfter(60_000), disabled: false })).toBe(true)
    expect(isQuotaBucketExhausted({ name: '5h', disabled: false })).toBe(false)
    expect(
      isQuotaBucketExhausted({ name: '5h', remainingFraction: 0, resetTime: isoAfter(60_000), disabled: true }),
    ).toBe(false)
  })

  it('scopes reset delay resolution to the active model quota group and fails closed on long or invalid windows', () => {
    const snap = makeTwoGroupSnapshot(
      [
        {
          name: 'Weekly',
          window: 'weekly',
          remainingFraction: 0.7,
          resetTime: isoAfter(5 * 24 * 3600_000),
          disabled: false,
        },
        { name: 'Five Hour', window: '5h', remainingFraction: 0, resetTime: isoAfter(25 * 60_000), disabled: false },
      ],
      [
        {
          name: 'Weekly',
          window: 'weekly',
          remainingFraction: 0,
          resetTime: isoAfter(4 * 24 * 3600_000),
          disabled: false,
        },
        { name: 'Five Hour', window: '5h', remainingFraction: 0, resetTime: isoAfter(15 * 60_000), disabled: false },
      ],
    )
    // Gemini model only checks Gemini Models (ignores Claude's 4-day weekly lockout)
    expect(resolveShortQuotaResetDelay(snap, 'gemini-4-neon', BASE_NOW)).toEqual({
      delayMs: 25 * 60_000,
      resetAtMs: BASE_NOW + 25 * 60_000,
      groupName: 'Gemini Models',
    })
    // Claude model sees exhausted 4-day weekly bucket -> fails closed
    expect(resolveShortQuotaResetDelay(snap, 'claude-opus-5-5', BASE_NOW)).toBeUndefined()
    // Unknown model with multiple groups -> ambiguous, fails closed
    expect(resolveShortQuotaResetDelay(snap, 'mystery-model-1', BASE_NOW)).toBeUndefined()

    // Single group falls back when model is unknown; picks latest reset across multiple exhausted buckets
    const bothShort = makeSnapshot([
      {
        id: 'pool',
        name: 'Shared Pool',
        buckets: [
          { name: '5h', remainingFraction: 0, resetTime: isoAfter(20 * 60_000), disabled: false },
          { name: 'weekly', remainingFraction: 0, resetTime: isoAfter(120 * 60_000), disabled: false },
        ],
      },
    ])
    expect(resolveShortQuotaResetDelay(bothShort, 'unknown-model', BASE_NOW)).toEqual({
      delayMs: 120 * 60_000,
      resetAtMs: BASE_NOW + 120 * 60_000,
      groupName: 'Shared Pool',
    })

    // Proto3 omitted remaining_fraction on 5h bucket resolves cleanly
    const proto3Zero = makeTwoGroupSnapshot(
      [
        {
          name: 'Weekly',
          window: 'weekly',
          remainingFraction: 0.84,
          resetTime: isoAfter(5 * 24 * 3600_000),
          disabled: false,
        },
        { name: 'Five Hour', window: '5h', resetTime: isoAfter(18 * 60_000), disabled: false },
      ],
      [{ name: 'Five Hour', window: '5h', remainingFraction: 1, disabled: false }],
    )
    expect(resolveShortQuotaResetDelay(proto3Zero, 'gemini-pro-orchestrator-neon', BASE_NOW)?.delayMs).toBe(18 * 60_000)

    // Past reset time, missing reset time, non-exhausted transient 429, error snapshot, or >6h cap all fail closed
    const pastReset = makeSnapshot([
      { name: 'Gemini', buckets: [{ name: '5h', remainingFraction: 0, resetTime: isoAfter(-5_000), disabled: false }] },
    ])
    expect(resolveShortQuotaResetDelay(pastReset, 'gemini-4-neon', BASE_NOW)).toBeUndefined()
    const missingReset = makeSnapshot([
      { name: 'Gemini', buckets: [{ name: '5h', remainingFraction: 0, disabled: false }] },
    ])
    expect(resolveShortQuotaResetDelay(missingReset, 'gemini-4-neon', BASE_NOW)).toBeUndefined()
    const healthy = makeSnapshot([
      {
        name: 'Gemini',
        buckets: [{ name: '5h', remainingFraction: 0.9, resetTime: isoAfter(60_000), disabled: false }],
      },
    ])
    expect(resolveShortQuotaResetDelay(healthy, 'gemini-4-neon', BASE_NOW)).toBeUndefined()
    const gatewayErr = makeSnapshot([], {
      status: 'error',
      error: { code: 'gateway-unsupported', message: 'unsupported' },
    })
    expect(resolveShortQuotaResetDelay(gatewayErr, 'gemini-4-neon', BASE_NOW)).toBeUndefined()
    const overCap = makeSnapshot([
      {
        name: 'Gemini',
        buckets: [
          { name: '5h', remainingFraction: 0, resetTime: isoAfter(DEFAULT_QUOTA_RETRY_MAX_WAIT_MS), disabled: false },
        ],
      },
    ])
    expect(resolveShortQuotaResetDelay(overCap, 'gemini-4-neon', BASE_NOW)).toBeUndefined()
  })

  it('waits until confirmed reset, emits llm/retry & llm/retry-started, clears cache, prepares conversation, and retries', async () => {
    const resetMs = 20 * 60_000
    const readCalls: Array<{ model?: string; force: true }> = []
    const invalidated: Array<string | undefined> = []
    const beforeRetryCalls: Array<{ sessionId?: string; reason: 'reset' | 'account' }> = []
    const waitDelays: number[] = []

    const quotaRetry = createAntigravityQuotaRetryHandler({
      readQuota: async (req) => {
        readCalls.push(req)
        return makeTwoGroupSnapshot(
          [{ name: 'Five Hour', window: '5h', remainingFraction: 0, resetTime: isoAfter(resetMs), disabled: false }],
          [{ name: 'Five Hour', window: '5h', remainingFraction: 1, disabled: false }],
        )
      },
      invalidateQuota: (accountId) => {
        invalidated.push(accountId)
      },
      enabled: () => true,
      activeAccount: () => ({ id: 'acc-1', revision: 1 }),
      beforeRetry: async (ctx) => {
        beforeRetryCalls.push(ctx)
      },
      now: () => BASE_NOW,
      wait: async (delayMs) => {
        waitDelays.push(delayMs)
        return true
      },
    })

    const { payload, events } = createFakePayload()
    let nextCalled = 0
    const action = await quotaRetry.handle(payload, async () => {
      nextCalled += 1
      return undefined
    })

    expect(action).toEqual({ kind: 'retry' })
    expect(nextCalled).toBe(0)
    expect(readCalls).toEqual([{ model: 'gemini-4-neon', force: true }])
    expect(waitDelays).toEqual([resetMs + DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS])
    expect(invalidated).toEqual(['acc-1'])
    expect(beforeRetryCalls).toEqual([{ sessionId: 'dsh-sess-1', reason: 'reset' }])

    expect(events).toHaveLength(2)
    expect(events[0]?.type).toBe('llm/retry')
    const scheduled = events[0]?.data as QuotaRetryScheduledEvent
    expect(scheduled.provider).toBe(AGY_PROVIDER_ID)
    expect(scheduled.mode).toBe('normal')
    expect(scheduled.retry).toBe(1)
    expect(scheduled.maxRetries).toBe(1)
    expect(scheduled.policyKey).toBe(scheduled.retryId)
    expect(scheduled.delayMs).toBe(resetMs + DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS)
    expect(scheduled.failure.code).toBe(AGY_TURN_ERROR.QUOTA)
    expect(scheduled.failure.status).toBe(429)
    expect(scheduled.failure.message).toContain('Gemini Models')
    expect(scheduled.failure.message).toContain(isoAfter(resetMs))
    expect(events[1]).toEqual({
      type: 'llm/retry-started',
      data: { retryId: scheduled.retryId, turn: 2, step: 1, retry: 1 },
    })
  })

  it('passes through immediately when disabled, wrong provider, or transient 429 with remaining quota', async () => {
    let readCount = 0
    let enabled = false
    const quotaRetry = createAntigravityQuotaRetryHandler({
      readQuota: async () => {
        readCount += 1
        return makeTwoGroupSnapshot(
          [{ name: '5h', window: '5h', remainingFraction: 0.85, resetTime: isoAfter(60_000), disabled: false }],
          [{ name: '5h', window: '5h', remainingFraction: 1, disabled: false }],
        )
      },
      enabled: () => enabled,
      now: () => BASE_NOW,
    })

    const p1 = createFakePayload()
    let nextCount = 0
    expect(
      await quotaRetry.handle(p1.payload, async () => {
        nextCount += 1
        return undefined
      }),
    ).toBeUndefined()
    expect(nextCount).toBe(1)
    expect(readCount).toBe(0)

    enabled = true
    const pWrongProvider = createFakePayload({ config: { provider: 'openai-codex', model: 'gpt-5' } })
    expect(
      await quotaRetry.handle(pWrongProvider.payload, async () => {
        nextCount += 1
        return undefined
      }),
    ).toBeUndefined()
    expect(nextCount).toBe(2)
    expect(readCount).toBe(0)

    const pTransient429 = createFakePayload({
      reason: { kind: 'error', failure: { code: AGY_TURN_ERROR.UPSTREAM_ERROR_NOTICE, status: 429, message: 'busy' } },
    })
    expect(
      await quotaRetry.handle(pTransient429.payload, async () => {
        nextCount += 1
        return undefined
      }),
    ).toBeUndefined()
    expect(nextCount).toBe(3)
    expect(readCount).toBe(1)
    expect(pTransient429.events).toHaveLength(0)
  })

  it('aborts immediately on user cancel during wait without calling beforeRetry or llm/retry-started', async () => {
    let beforeRetryCalled = 0
    let waitStarted!: () => void
    const waitEntered = new Promise<void>((resolve) => {
      waitStarted = resolve
    })

    const quotaRetry = createAntigravityQuotaRetryHandler({
      readQuota: async () =>
        makeSnapshot([
          {
            name: 'Gemini',
            buckets: [{ name: '5h', remainingFraction: 0, resetTime: isoAfter(30 * 60_000), disabled: false }],
          },
        ]),
      enabled: () => true,
      beforeRetry: () => {
        beforeRetryCalled += 1
      },
      now: () => BASE_NOW,
      wait: (_delayMs, signal) =>
        new Promise<boolean>((resolve) => {
          waitStarted()
          signal?.addEventListener('abort', () => resolve(false), { once: true })
        }),
    })

    const { payload, events, controller } = createFakePayload()
    const pending = quotaRetry.handle(payload, async () => undefined)
    await waitEntered
    controller.abort(new Error('user cancelled'))
    expect(await pending).toBeUndefined()
    expect(beforeRetryCalled).toBe(0)
    expect(events.map((e) => e.type)).toEqual(['llm/retry'])
  })

  it('ignores non-active account updates, wakes on active account switch, and exits when toggled off', async () => {
    let currentNow = BASE_NOW
    let activeAcc: { id: string; revision: number } | undefined = { id: 'acc-1', revision: 1 }
    let enabled = true
    const waitDelays: number[] = []
    const beforeRetryCalls: Array<{ sessionId?: string; reason: 'reset' | 'account' }> = []
    const waitEnteredCallbacks: Array<() => void> = []
    const nextWaitEntered = (): Promise<void> =>
      new Promise<void>((resolve) => {
        waitEnteredCallbacks.push(resolve)
      })

    const quotaRetry = createAntigravityQuotaRetryHandler({
      readQuota: async () =>
        makeSnapshot([
          {
            name: 'Gemini',
            buckets: [{ name: '5h', remainingFraction: 0, resetTime: isoAfter(30 * 60_000), disabled: false }],
          },
        ]),
      enabled: () => enabled,
      activeAccount: () => activeAcc,
      beforeRetry: (ctx) => {
        beforeRetryCalls.push(ctx)
      },
      now: () => currentNow,
      wait: (delayMs, signal) =>
        new Promise<boolean>((resolve) => {
          waitDelays.push(delayMs)
          waitEnteredCallbacks.shift()?.()
          const onAbort = (): void => resolve(false)
          signal?.addEventListener('abort', onAbort, { once: true })
        }),
    })

    // 1. Spurious account event (same id & revision) recomputes remaining delay and stays parked
    const first = createFakePayload()
    const wait1 = nextWaitEntered()
    const p1 = quotaRetry.handle(first.payload, async () => undefined)
    await wait1
    expect(waitDelays).toEqual([30 * 60_000 + DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS])
    currentNow = BASE_NOW + 10 * 60_000
    const wait2 = nextWaitEntered()
    quotaRetry.notifyAccountChanged()
    await wait2
    expect(waitDelays).toEqual([
      30 * 60_000 + DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS,
      20 * 60_000 + DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS,
    ])

    // 2. Real active account switch wakes immediately and retries with reason='account'
    activeAcc = { id: 'acc-2', revision: 1 }
    quotaRetry.notifyAccountChanged()
    expect(await p1).toEqual({ kind: 'retry' })
    expect(beforeRetryCalls).toEqual([{ sessionId: 'dsh-sess-1', reason: 'account' }])
    expect(first.events.map((e) => e.type)).toEqual(['llm/retry', 'llm/retry-started'])

    // 3. Disabling autoQuotaRetry hot-exits wait and falls through to next()
    currentNow = BASE_NOW
    const second = createFakePayload({ step: 2 })
    let nextCalled = 0
    const wait3 = nextWaitEntered()
    const p2 = quotaRetry.handle(second.payload, async () => {
      nextCalled += 1
      return undefined
    })
    await wait3
    enabled = false
    quotaRetry.notifyConfigurationChanged()
    expect(await p2).toBeUndefined()
    expect(nextCalled).toBe(1)
    expect(second.events.map((e) => e.type)).toEqual(['llm/retry'])

    // 4. Removing the active account (leaving no active account) exits wait to next() instead of retrying
    enabled = true
    const third = createFakePayload({ step: 3 })
    const wait4 = nextWaitEntered()
    const p3 = quotaRetry.handle(third.payload, async () => {
      nextCalled += 1
      return undefined
    })
    await wait4
    activeAcc = undefined
    quotaRetry.notifyAccountChanged()
    expect(await p3).toBeUndefined()
    expect(nextCalled).toBe(2)
  })

  it('handles active account switch and user cancel occurring while readQuota is in flight', async () => {
    let activeAcc: { id: string; revision: number } | undefined = { id: 'acc-1', revision: 1 }
    let resolveQuota!: (snap: QuotaSnapshot) => void
    const beforeReasons: Array<'reset' | 'account'> = []

    const quotaRetry = createAntigravityQuotaRetryHandler({
      readQuota: () =>
        new Promise<QuotaSnapshot>((resolve) => {
          resolveQuota = resolve
        }),
      enabled: () => true,
      activeAccount: () => activeAcc,
      beforeRetry: ({ reason }) => {
        beforeReasons.push(reason)
      },
      now: () => BASE_NOW,
    })

    // Account switches during in-flight readQuota -> retries immediately on new account
    const switchCase = createFakePayload()
    const pSwitch = quotaRetry.handle(switchCase.payload, async () => undefined)
    activeAcc = { id: 'acc-2', revision: 1 }
    resolveQuota(makeSnapshot([{ name: 'Gemini', buckets: [{ name: '5h', remainingFraction: 1, disabled: false }] }]))
    expect(await pSwitch).toEqual({ kind: 'retry' })
    expect(beforeReasons).toEqual(['account'])
    expect(switchCase.events.map((e) => e.type)).toEqual(['llm/retry', 'llm/retry-started'])

    // User aborts during in-flight readQuota -> returns undefined immediately without publishing llm/retry
    const abortCase = createFakePayload({ step: 2 })
    const pAbort = quotaRetry.handle(abortCase.payload, async () => undefined)
    abortCase.controller.abort(new Error('cancelled during usage read'))
    expect(await pAbort).toBeUndefined()
    expect(abortCase.events).toHaveLength(0)
  })

  it('caps consecutive waits on the same (turn, step, account) and drains cleanly on dispose()', async () => {
    let activeAcc = { id: 'acc-1', revision: 1 }
    const quotaRetry = createAntigravityQuotaRetryHandler({
      readQuota: async () =>
        makeSnapshot([
          {
            name: 'Gemini',
            buckets: [{ name: '5h', remainingFraction: 0, resetTime: isoAfter(60_000), disabled: false }],
          },
        ]),
      enabled: () => true,
      activeAccount: () => activeAcc,
      now: () => BASE_NOW,
      wait: async () => true,
      maxWaitsPerStep: 2,
    })

    const shared = createFakePayload()
    expect(await quotaRetry.handle(shared.payload, async () => undefined)).toEqual({ kind: 'retry' })
    expect(await quotaRetry.handle(shared.payload, async () => undefined)).toEqual({ kind: 'retry' })
    let fallback = 0
    expect(
      await quotaRetry.handle(shared.payload, async () => {
        fallback += 1
        return undefined
      }),
    ).toBeUndefined()
    expect(fallback).toBe(1)

    // Switching accounts resets the per-account budget for the same step
    activeAcc = { id: 'acc-2', revision: 1 }
    expect(await quotaRetry.handle(shared.payload, async () => undefined)).toEqual({ kind: 'retry' })

    // dispose() aborts any in-flight wait and resolves cleanly
    let waitStarted!: () => void
    const entered = new Promise<void>((r) => {
      waitStarted = r
    })
    const disposable = createAntigravityQuotaRetryHandler({
      readQuota: async () =>
        makeSnapshot([
          {
            name: 'Gemini',
            buckets: [{ name: '5h', remainingFraction: 0, resetTime: isoAfter(60_000), disabled: false }],
          },
        ]),
      enabled: () => true,
      now: () => BASE_NOW,
      wait: (_ms, signal) =>
        new Promise<boolean>((resolve) => {
          waitStarted()
          signal?.addEventListener('abort', () => resolve(false), { once: true })
        }),
    })
    const p = disposable.handle(createFakePayload().payload, async () => undefined)
    await entered
    await disposable.dispose()
    expect(await p).toBeUndefined()
  })

  it('end-to-end: prepares reused AntigravityAcpAdapter conversation before retry so same-step retry succeeds instead of AGY_SESSION_UNRECOVERABLE', async () => {
    const runScenario = async (simulateIdleEviction: boolean): Promise<void> => {
      const dir = tempDirs.create('agy-quota-retry-e2e-')
      const sessionStore = createFileSessionStore(dir)
      const catalog = new CatalogStore({ cacheDir: dir })
      let handlers!: AgentLinkHandlers
      let newSessionCount = 0
      let promptCall = 0
      const closedSessions: string[] = []

      let link = createMockAgentLink({
        newSession: async () => {
          newSessionCount += 1
          return {
            sessionId: `acp-sess-${newSessionCount}`,
            configOptions: configOptionsFor('gemini-4-neon', 'medium'),
          }
        },
        closeSession: async (sessionId: string) => {
          closedSessions.push(sessionId)
        },
        prompt: async ({ sessionId }: { sessionId: string }) => {
          promptCall += 1
          if (promptCall === 1) {
            handlers.onSessionUpdate?.({
              sessionId,
              update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Turn 1 OK' } },
            } as never)
            return { stopReason: 'end_turn' as const }
          }
          if (promptCall === 2) {
            handlers.onSessionUpdate?.({
              sessionId,
              update: {
                sessionUpdate: 'agent_message_chunk',
                content: { type: 'text', text: '\n⚠ 5-hour usage limit reached. Resets in 20m.\n' },
              },
            } as never)
            return { stopReason: 'end_turn' as const }
          }
          handlers.onSessionUpdate?.({
            sessionId,
            update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Turn 2 Resumed OK' } },
          } as never)
          return { stopReason: 'end_turn' as const }
        },
      })

      const adapter = new AntigravityAcpAdapter({
        catalog,
        getLink: async (h) => {
          handlers = h
          return link
        },
        recycleLink: async () => undefined,
        resolveAccount: () => ({ id: 'acc-1', revision: 1 }),
        sessionStore,
        cwd: dir,
        readSettings: () => ({ resumeSessions: true, cancelGraceMs: 50, idleRecycleMs: 0 }),
      })

      try {
        const u1 = createUserMessage({ content: [{ type: 'text', text: 'hello' }], source: { kind: 'user' } })
        const turn1Opts: GenerateOptions = {
          provider: AGY_PROVIDER_ID,
          model: 'gemini-4-neon',
          sessionId: 'dsh-conv-1' as never,
          messages: [u1],
        }
        const drain = async (opts: GenerateOptions): Promise<{ text: string; finish?: StreamChunk }> => {
          let text = ''
          let finish: StreamChunk | undefined
          for await (const chunk of adapter.stream(opts)) {
            if (chunk.type === 'block-end' && chunk.block.type === 'text') text += chunk.block.text
            if (chunk.type === 'finish') finish = chunk
          }
          return { text, finish }
        }

        // Turn 1 establishes a reusable live session
        const r1 = await drain(turn1Opts)
        expect(r1.text).toBe('Turn 1 OK')
        expect(newSessionCount).toBe(1)

        // Turn 2 reuses the live session and hits 5-hour quota exhaustion
        const u2 = createUserMessage({ content: [{ type: 'text', text: 'continue task' }], source: { kind: 'user' } })
        const turn2Opts: GenerateOptions = {
          provider: AGY_PROVIDER_ID,
          model: 'gemini-4-neon',
          sessionId: 'dsh-conv-1' as never,
          messages: [
            u1,
            createAssistantMessage({
              content: [{ type: 'text', text: 'Turn 1 OK' }],
              source: { provider: AGY_PROVIDER_ID, model: 'gemini-4-neon' },
            }),
            u2,
          ],
        }
        const r2 = await drain(turn2Opts)
        expect(r2.finish?.type).toBe('finish')
        const r2Failure =
          r2.finish?.type === 'finish' && r2.finish.reason.kind === 'error' ? r2.finish.reason.failure : undefined
        expect(r2Failure?.code).toBe(AGY_TURN_ERROR.QUOTA)
        expect(newSessionCount).toBe(1)

        // Optionally simulate idle recycle during a long wait (only persisted session map remains)
        if (simulateIdleEviction) {
          adapter.releaseConversation('dsh-conv-1')
          link = createMockAgentLink({
            newSession: link.newSession,
            closeSession: link.closeSession,
            prompt: link.prompt,
          })
        }

        // Quota retry waits and prepares conversation for clean same-step retry
        const quotaRetry = createAntigravityQuotaRetryHandler({
          readQuota: async () =>
            makeTwoGroupSnapshot(
              [
                {
                  name: 'Five Hour',
                  window: '5h',
                  remainingFraction: 0,
                  resetTime: isoAfter(20 * 60_000),
                  disabled: false,
                },
              ],
              [{ name: 'Five Hour', window: '5h', remainingFraction: 1, disabled: false }],
            ),
          enabled: () => true,
          activeAccount: () => ({ id: 'acc-1', revision: 1 }),
          beforeRetry: async ({ sessionId }) => {
            if (sessionId) await adapter.prepareConversationForRetry(sessionId)
          },
          now: () => BASE_NOW,
          wait: async () => true,
        })

        const { payload } = createFakePayload({
          agent: { session: { id: 'dsh-conv-1', append: () => undefined } },
          reason: { kind: 'error', failure: r2Failure as LlmFailure },
        })
        expect(await quotaRetry.handle(payload, async () => undefined)).toEqual({ kind: 'retry' })
        if (!simulateIdleEviction) {
          expect(closedSessions).toContain('acp-sess-1')
        }

        // Re-sending the exact same Turn 2 options must succeed via fresh session cold replay
        const r2Retry = await drain(turn2Opts)
        expect(r2Retry.text).toBe('Turn 2 Resumed OK')
        expect(r2Retry.finish?.type === 'finish' && r2Retry.finish.reason.kind).toBe('stop')
        expect(newSessionCount).toBe(2)
      } finally {
        await adapter.dispose()
        await sessionStore.close()
      }
    }

    await runScenario(false)
    await runScenario(true)
  })

  it('QuotaStore.subscribeUpdated fans out refreshes to shared subscribers and unsubscribes cleanly', async () => {
    const dir = tempDirs.create('agy-quota-sub-')
    const store = new QuotaStore({
      accounts: {
        active: () => ({ id: 'acc-1', home: dir, dir, revision: 1, alias: 'A' }),
        resolve: (id: string) =>
          id === 'acc-1' ? { id: 'acc-1', home: dir, dir, revision: 1, alias: 'A' } : undefined,
      } as never,
      resolveCli: () => ({
        cliPath: '/fake/agy',
        run: async () => ({
          exitCode: 0,
          stdout: JSON.stringify({
            status: 'SUCCESS',
            command: {
              name: 'usage',
              data: { groups: [{ name: 'Gemini', buckets: [{ name: '5h', remaining_fraction: 0.5 }] }] },
            },
          }),
          stderr: '',
        }),
      }),
    })
    const received: Array<{ accountId: string; status: string }> = []
    const unsub = store.subscribeUpdated((accountId, snapshot) => {
      received.push({ accountId, status: snapshot.status })
    })
    try {
      await store.read({ force: true })
      expect(received).toEqual([{ accountId: 'acc-1', status: 'ok' }])
      unsub()
      await store.read({ force: true })
      expect(received).toHaveLength(1)
    } finally {
      store.dispose()
    }
  })
})
