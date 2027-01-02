/**
 * Antigravity ACP 额度到期自动等待刷新与无感续跑（对标 Codex Subscription `createCodexQuotaRetryHandler`）。
 *
 * 工作机制：
 * - 仅在热更新开关 `autoQuotaRetry` 开启且请求因 `QUOTA` / `RATE_LIMIT` / HTTP 429 失败时触发；
 * - 调用共享 `QuotaStore` 强制拉取最新 `agy usage --json`，仅当目标模型所属额度组存在已耗尽桶
 *   且所有已耗尽桶均在等待上限（默认 6 小时，覆盖 5 小时滚动窗并排除多日周限额）内重置时才进入等待；
 * - 等待期间通过会话事件发布标准 `llm/retry`（含重置时间与倒计时），支持用户随时取消、
 *   切换/重登账号即时唤醒、以及关闭 `autoQuotaRetry` 热更新立即退出；
 * - 等待完成后在重试前清理已推进的会话游标与旧 ACP 句柄，确保 `dsh-agent-loop` 原地重发同一步
 *   时按干净冷重放无缝续跑，不会误触 `AGY_SESSION_UNRECOVERABLE`。
 */
import { randomUUID } from 'node:crypto'
import type { LlmFailure } from '@deepseek-ai/dsh-llm'
import { withAbort } from '../core/abort.js'
import { AGY_TURN_ERROR } from '../core/errors.js'
import { groupedQuotas, resolveQuotaGroupForModel } from '../shared/model-groups.js'
import type { QuotaBucket, QuotaSnapshot } from '../shared/rpc-contract.js'

export const DEFAULT_QUOTA_RETRY_PROVIDER = 'antigravity-acp'
/** 默认最大等待上限（6 小时：完整覆盖 5 小时滚动窗口并拒绝多日周限额）。 */
export const DEFAULT_QUOTA_RETRY_MAX_WAIT_MS = 360 * 60 * 1000
/** 重置时刻后的额外安全缓冲（10 秒），避免临界时钟偏差导致立即再次撞限额。 */
export const DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS = 10_000
/** 同一步在同一账号上最多连续自动等待次数（防止上游异常漂移重置时间引发死循环）。 */
export const DEFAULT_MAX_QUOTA_WAITS_PER_STEP = 3

const EXHAUSTED_REMAINING_FRACTION = 0.001
const EXHAUSTED_REMAINING_PCT = 0.1

export interface QuotaRetryScheduledEvent {
  readonly retryId: string
  readonly turn: number
  readonly step: number
  readonly provider: string
  readonly mode: 'normal'
  readonly policyKey: string
  readonly retry: number
  readonly maxRetries: number
  readonly delayMs: number
  readonly failure: LlmFailure
}

export interface QuotaRetryStartedEvent {
  readonly retryId: string
  readonly turn: number
  readonly step: number
  readonly retry: number
}

export interface QuotaRetrySession {
  readonly id?: string
  append(type: 'llm/retry', data: QuotaRetryScheduledEvent): unknown
  append(type: 'llm/retry-started', data: QuotaRetryStartedEvent): unknown
}

export interface QuotaRetryAgent {
  readonly session?: QuotaRetrySession
}

export interface QuotaRetryRequestFinishPayload {
  readonly agent?: QuotaRetryAgent
  readonly turn: number
  readonly step: number
  readonly config?: {
    readonly provider?: string
    readonly model?: string
  }
  readonly reason?: {
    readonly kind: string
    readonly failure?: LlmFailure
  }
  readonly signal?: AbortSignal
}

export type QuotaRetryRequestFinishAction = { readonly kind: 'retry' } | undefined

export type QuotaRetryWakeReason = 'reset' | 'account' | 'configuration' | 'cancelled'

export interface ShortQuotaResetMatch {
  readonly delayMs: number
  readonly resetAtMs: number
  readonly groupName: string
}

export interface QuotaRetryActiveAccountRef {
  readonly id: string
  readonly revision: number
}

export interface AntigravityQuotaRetryOptions {
  readonly provider?: string
  readonly readQuota: (
    request: { readonly model?: string; readonly force: true },
    signal?: AbortSignal,
  ) => Promise<QuotaSnapshot>
  readonly invalidateQuota?: (accountId?: string) => void
  readonly enabled: () => boolean
  readonly activeAccount?: () => QuotaRetryActiveAccountRef | undefined
  readonly beforeRetry?: (context: {
    readonly sessionId?: string
    readonly reason: 'reset' | 'account'
  }) => Promise<void> | void
  readonly now?: () => number
  readonly wait?: (delayMs: number, signal?: AbortSignal) => Promise<boolean>
  readonly maxWaitMs?: number
  readonly resetMarginMs?: number
  readonly maxWaitsPerStep?: number
  readonly log?: { info(message: string): void; warn(message: string, error?: unknown): void }
}

export interface AntigravityQuotaRetryController {
  readonly handle: (
    payload: QuotaRetryRequestFinishPayload,
    next: () => Promise<QuotaRetryRequestFinishAction>,
  ) => Promise<QuotaRetryRequestFinishAction>
  notifyAccountChanged(): void
  notifyConfigurationChanged(): void
  dispose(): Promise<void>
}

/** 判断某次请求失败是否属于可经额度查询核实的候选失败。 */
export function isQuotaRetryCandidateFailure(failure: LlmFailure | undefined): failure is LlmFailure {
  if (!failure || typeof failure.code !== 'string') return false
  if (failure.code === AGY_TURN_ERROR.QUOTA || failure.code === 'RATE_LIMIT') return true
  return failure.code === AGY_TURN_ERROR.UPSTREAM_ERROR_NOTICE && failure.status === 429
}

/**
 * 判断单个额度桶是否处于已耗尽状态：
 * - 禁用桶不参与判定；
 * - 优先使用显式 `remainingFraction` / `remainingPct` / `remainingAmount`；
 * - 兼容 protobuf3 JSON 省略零值（`remaining_fraction: 0` 被省略但保留有效 `reset_time`）。
 */
export function isQuotaBucketExhausted(bucket: QuotaBucket): boolean {
  if (bucket.disabled) return false
  if (typeof bucket.remainingFraction === 'number' && Number.isFinite(bucket.remainingFraction)) {
    return bucket.remainingFraction <= EXHAUSTED_REMAINING_FRACTION
  }
  if (typeof bucket.remainingPct === 'number' && Number.isFinite(bucket.remainingPct)) {
    return bucket.remainingPct <= EXHAUSTED_REMAINING_PCT
  }
  if (typeof bucket.remainingAmount === 'number' && Number.isFinite(bucket.remainingAmount)) {
    return bucket.remainingAmount <= 0
  }
  return typeof bucket.resetTime === 'string' && bucket.resetTime.trim().length > 0
}

/**
 * 根据最新 `agy usage --json` 快照，解析目标模型所属额度组的最晚短周期重置等待时长。
 * 任一已耗尽桶缺少可解析重置时间、重置时间已过期、或超出 `maxWaitMs` 时均严格 fail-closed 返回 `undefined`。
 */
export function resolveShortQuotaResetDelay(
  snapshot: QuotaSnapshot | null | undefined,
  model: string | undefined,
  nowMs: number,
  maxWaitMs: number = DEFAULT_QUOTA_RETRY_MAX_WAIT_MS,
  resetMarginMs: number = DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS,
): ShortQuotaResetMatch | undefined {
  if (snapshot?.status !== 'ok') return undefined
  if (!Number.isFinite(nowMs) || !Number.isFinite(maxWaitMs) || maxWaitMs <= 0) return undefined
  if (!Number.isFinite(resetMarginMs) || resetMarginMs < 0) return undefined

  const groups = groupedQuotas(snapshot)
  if (groups.length === 0) return undefined
  const target = resolveQuotaGroupForModel(groups, model)?.group ?? (groups.length === 1 ? groups[0] : undefined)
  if (!target) return undefined

  let latestDelayMs: number | undefined
  let latestResetAtMs: number | undefined
  for (const bucket of target.buckets) {
    if (bucket.disabled || !isQuotaBucketExhausted(bucket)) continue
    const resetAtMs = typeof bucket.resetTime === 'string' ? Date.parse(bucket.resetTime) : Number.NaN
    if (!Number.isFinite(resetAtMs)) return undefined
    const delayMs = resetAtMs - nowMs
    if (delayMs <= 0 || delayMs + resetMarginMs > maxWaitMs) return undefined
    if (latestDelayMs === undefined || delayMs > latestDelayMs) {
      latestDelayMs = delayMs
      latestResetAtMs = resetAtMs
    }
  }
  if (latestDelayMs === undefined || latestResetAtMs === undefined) return undefined
  return {
    delayMs: latestDelayMs,
    resetAtMs: latestResetAtMs,
    groupName: target.name,
  }
}

export function cancellableDelay(delayMs: number, signal?: AbortSignal): Promise<boolean> {
  if (signal?.aborted) return Promise.resolve(false)
  if (delayMs <= 0) return Promise.resolve(true)
  return new Promise<boolean>((resolve) => {
    const onAbort = (): void => {
      clearTimeout(timer)
      resolve(false)
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve(true)
    }, delayMs)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

interface WakeSignal {
  revision(): number
  notify(reason: 'account' | 'configuration'): void
  wait(since: number, signal?: AbortSignal): Promise<QuotaRetryWakeReason>
}

function createWakeSignal(): WakeSignal {
  let revision = 0
  let lastReason: 'account' | 'configuration' = 'configuration'
  const waiters = new Set<(reason: 'account' | 'configuration') => void>()

  const notify = (nextReason: 'account' | 'configuration'): void => {
    revision += 1
    lastReason = nextReason
    for (const waiter of [...waiters]) waiter(nextReason)
  }

  const wait = (since: number, signal?: AbortSignal): Promise<QuotaRetryWakeReason> => {
    if (revision !== since) return Promise.resolve(lastReason)
    if (signal?.aborted) return Promise.resolve('cancelled')
    return new Promise<QuotaRetryWakeReason>((resolve) => {
      const settle = (value: QuotaRetryWakeReason): void => {
        waiters.delete(settle)
        signal?.removeEventListener('abort', onAbort)
        resolve(value)
      }
      const onAbort = (): void => settle('cancelled')
      waiters.add(settle)
      signal?.addEventListener('abort', onAbort, { once: true })
      if (revision !== since) settle(lastReason)
    })
  }

  return {
    revision: () => revision,
    notify,
    wait,
  }
}

async function waitForResetOrWake(
  delayMs: number,
  signal: AbortSignal | undefined,
  wait: (delayMs: number, signal?: AbortSignal) => Promise<boolean>,
  wakeSignal: WakeSignal,
  revision: number,
): Promise<QuotaRetryWakeReason> {
  const controller = new AbortController()
  const fusedSignal = signal === undefined ? controller.signal : AbortSignal.any([signal, controller.signal])
  const delayed = Promise.resolve(wait(delayMs, fusedSignal)).then((completed) => (completed ? 'reset' : 'cancelled'))
  try {
    return await Promise.race([delayed, wakeSignal.wait(revision, fusedSignal)])
  } finally {
    controller.abort()
  }
}

function publishScheduledRetry(input: {
  readonly agent: QuotaRetryAgent | undefined
  readonly turn: number
  readonly step: number
  readonly provider: string
  readonly failure: LlmFailure
  readonly delayMs: number
  readonly message: string
}): QuotaRetryStartedEvent | undefined {
  const session = input.agent?.session
  if (
    !session ||
    typeof session.append !== 'function' ||
    !Number.isSafeInteger(input.turn) ||
    !Number.isSafeInteger(input.step)
  ) {
    return undefined
  }
  const retryId = `antigravity-quota-${randomUUID()}`
  const visibleFailure: LlmFailure = {
    code: input.failure.code,
    message: input.message,
    ...(typeof input.failure.status === 'number' &&
    Number.isInteger(input.failure.status) &&
    input.failure.status >= 100 &&
    input.failure.status <= 599
      ? { status: input.failure.status }
      : {}),
    ...(typeof input.failure.requestId === 'string' && input.failure.requestId.length > 0
      ? { requestId: input.failure.requestId }
      : {}),
  }
  try {
    session.append('llm/retry', {
      retryId,
      turn: input.turn,
      step: input.step,
      provider: input.provider,
      mode: 'normal',
      policyKey: retryId,
      retry: 1,
      maxRetries: 1,
      delayMs: Math.max(0, Math.round(input.delayMs)),
      failure: visibleFailure,
    })
    return {
      retryId,
      turn: input.turn,
      step: input.step,
      retry: 1,
    }
  } catch {
    return undefined
  }
}

function publishRetryStarted(agent: QuotaRetryAgent | undefined, scheduled: QuotaRetryStartedEvent): boolean {
  try {
    agent?.session?.append('llm/retry-started', scheduled)
    return true
  } catch {
    return false
  }
}

function accountKeyOf(account: QuotaRetryActiveAccountRef | undefined): string {
  return account ? `${account.id}:${account.revision}` : ''
}

export function createAntigravityQuotaRetryHandler(
  options: AntigravityQuotaRetryOptions,
): AntigravityQuotaRetryController {
  const provider = options.provider ?? DEFAULT_QUOTA_RETRY_PROVIDER
  const now = options.now ?? (() => Date.now())
  const wait = options.wait ?? cancellableDelay
  const maxWaitMs = options.maxWaitMs ?? DEFAULT_QUOTA_RETRY_MAX_WAIT_MS
  const resetMarginMs = options.resetMarginMs ?? DEFAULT_QUOTA_RETRY_RESET_MARGIN_MS
  const maxWaitsPerStep = options.maxWaitsPerStep ?? DEFAULT_MAX_QUOTA_WAITS_PER_STEP

  if (!Number.isFinite(maxWaitMs) || maxWaitMs <= 0 || !Number.isFinite(resetMarginMs) || resetMarginMs < 0) {
    throw new TypeError('quota retry requires a positive wait cap and non-negative reset margin')
  }
  if (!Number.isSafeInteger(maxWaitsPerStep) || maxWaitsPerStep <= 0) {
    throw new TypeError('quota retry requires a positive integer maxWaitsPerStep')
  }

  const wakeSignal = createWakeSignal()
  const lifetime = new AbortController()
  const activeWaits = new Set<Promise<QuotaRetryRequestFinishAction>>()
  const stepWaitCounts = new WeakMap<object, { turn: number; step: number; accountKey: string; count: number }>()

  const currentAccount = (): QuotaRetryActiveAccountRef | undefined => options.activeAccount?.()

  const readStepWaitCount = (agent: QuotaRetryAgent | undefined, turn: number, step: number, key: string): number => {
    if (!agent) return 0
    const entry = stepWaitCounts.get(agent)
    if (!entry || entry.turn !== turn || entry.step !== step || entry.accountKey !== key) return 0
    return entry.count
  }

  const bumpStepWaitCount = (agent: QuotaRetryAgent | undefined, turn: number, step: number, key: string): void => {
    if (!agent) return
    const prev = readStepWaitCount(agent, turn, step, key)
    stepWaitCounts.set(agent, { turn, step, accountKey: key, count: prev + 1 })
  }

  const run = async (
    payload: QuotaRetryRequestFinishPayload,
    next: () => Promise<QuotaRetryRequestFinishAction>,
  ): Promise<QuotaRetryRequestFinishAction> => {
    if (lifetime.signal.aborted) return undefined
    if (payload.config?.provider !== provider) return next()
    if (payload.reason?.kind !== 'error') return next()
    const failure = payload.reason.failure
    if (!isQuotaRetryCandidateFailure(failure) || !options.enabled()) return next()
    if (payload.signal?.aborted) return undefined

    const fusedSignal = payload.signal ? AbortSignal.any([payload.signal, lifetime.signal]) : lifetime.signal
    const initialAccount = currentAccount()
    const initialAccountKey = accountKeyOf(initialAccount)
    if (readStepWaitCount(payload.agent, payload.turn, payload.step, initialAccountKey) >= maxWaitsPerStep) {
      options.log?.warn(
        `antigravity-acp: 本步已连续自动等待额度 ${maxWaitsPerStep} 次仍未恢复，放弃继续等待并交回错误处理`,
      )
      return next()
    }

    let wakeRevision = wakeSignal.revision()
    let snapshot: QuotaSnapshot
    try {
      snapshot = await withAbort(
        options.readQuota(
          { ...(payload.config?.model ? { model: payload.config.model } : {}), force: true },
          fusedSignal,
        ),
        fusedSignal,
      )
    } catch {
      if (fusedSignal.aborted) return undefined
      return next()
    }

    if (fusedSignal.aborted) return undefined
    if (!options.enabled()) return next()

    // 若在拉取额度期间用户已切换或重登活跃账号，直接安排在最新账号上立即重试。
    const accountAfterRead = currentAccount()
    const accountKeyAfterRead = accountKeyOf(accountAfterRead)
    if (initialAccountKey && accountKeyAfterRead && accountKeyAfterRead !== initialAccountKey) {
      if (readStepWaitCount(payload.agent, payload.turn, payload.step, accountKeyAfterRead) >= maxWaitsPerStep) {
        return next()
      }
      const scheduled = publishScheduledRetry({
        agent: payload.agent,
        turn: payload.turn,
        step: payload.step,
        provider,
        failure,
        delayMs: 0,
        message: 'Antigravity active account changed during quota check; retrying on the newly selected account.',
      })
      if (!scheduled) return next()
      bumpStepWaitCount(payload.agent, payload.turn, payload.step, accountKeyAfterRead)
      try {
        options.invalidateQuota?.(undefined)
      } catch {
        // 清理缓存失败不阻断续跑
      }
      try {
        await options.beforeRetry?.({ sessionId: payload.agent?.session?.id, reason: 'account' })
      } catch (error) {
        options.log?.warn('antigravity-acp: 额度重试前重置会话失败，放弃自动续跑', error)
        return next()
      }
      if (fusedSignal.aborted) return undefined
      if (!publishRetryStarted(payload.agent, scheduled)) return next()
      options.log?.info('antigravity-acp: 额度核实期间检测到活跃账号切换，立即在新账号上自动重试')
      return { kind: 'retry' }
    }

    const observedAtMs = now()
    const reset = resolveShortQuotaResetDelay(snapshot, payload.config?.model, observedAtMs, maxWaitMs, resetMarginMs)
    if (!reset) return next()

    const totalDelayMs = Math.max(0, Math.round(reset.delayMs + resetMarginMs))
    const targetWakeAtMs = reset.resetAtMs + resetMarginMs
    const scheduled = publishScheduledRetry({
      agent: payload.agent,
      turn: payload.turn,
      step: payload.step,
      provider,
      failure,
      delayMs: totalDelayMs,
      message:
        `Antigravity quota exhausted (${reset.groupName}). Waiting for quota reset at ` +
        `${new Date(reset.resetAtMs).toISOString()}; retrying automatically.`,
    })
    if (!scheduled) return next()
    bumpStepWaitCount(payload.agent, payload.turn, payload.step, initialAccountKey)
    options.log?.info(
      `antigravity-acp: 确认额度耗尽（${reset.groupName}），将在 ${new Date(reset.resetAtMs).toISOString()} 重置后自动续跑（等待 ${Math.ceil(totalDelayMs / 1000)}s）`,
    )

    let waitOutcome: 'reset' | 'account' = 'reset'
    let remainingDelayMs = totalDelayMs
    while (true) {
      const reason = await waitForResetOrWake(remainingDelayMs, fusedSignal, wait, wakeSignal, wakeRevision)
      if (reason === 'cancelled' || fusedSignal.aborted) return undefined
      if (!options.enabled()) return next()
      if (reason === 'account') {
        wakeRevision = wakeSignal.revision()
        const nextAccountKey = accountKeyOf(currentAccount())
        if (options.activeAccount && nextAccountKey === initialAccountKey) {
          const remaining = targetWakeAtMs - now()
          if (remaining <= 0) {
            waitOutcome = 'reset'
            break
          }
          remainingDelayMs = remaining
          continue
        }
        if (options.activeAccount && !nextAccountKey) {
          return next()
        }
        waitOutcome = 'account'
        break
      }
      if (reason === 'configuration') {
        wakeRevision = wakeSignal.revision()
        const remaining = targetWakeAtMs - now()
        if (remaining <= 0) {
          waitOutcome = 'reset'
          break
        }
        remainingDelayMs = remaining
        continue
      }
      waitOutcome = 'reset'
      break
    }

    try {
      options.invalidateQuota?.(waitOutcome === 'reset' ? initialAccount?.id : undefined)
    } catch {
      // 清理缓存失败不阻断续跑
    }
    if (fusedSignal.aborted) return undefined
    try {
      await options.beforeRetry?.({ sessionId: payload.agent?.session?.id, reason: waitOutcome })
    } catch (error) {
      options.log?.warn('antigravity-acp: 额度重试前重置会话失败，放弃自动续跑', error)
      return next()
    }
    if (fusedSignal.aborted) return undefined
    if (!publishRetryStarted(payload.agent, scheduled)) return next()
    options.log?.info(
      waitOutcome === 'account'
        ? 'antigravity-acp: 活跃账号已变更，提前结束额度等待并自动重试'
        : 'antigravity-acp: 额度重置等待完成，自动重试本步请求',
    )
    return { kind: 'retry' }
  }

  const handle = (
    payload: QuotaRetryRequestFinishPayload,
    next: () => Promise<QuotaRetryRequestFinishAction>,
  ): Promise<QuotaRetryRequestFinishAction> => {
    const operation = run(payload, next).finally(() => {
      activeWaits.delete(operation)
    })
    activeWaits.add(operation)
    return operation
  }

  return {
    handle,
    notifyAccountChanged: () => wakeSignal.notify('account'),
    notifyConfigurationChanged: () => wakeSignal.notify('configuration'),
    dispose: async () => {
      lifetime.abort(new Error('antigravity-acp quota retry disposed'))
      await Promise.allSettled([...activeWaits])
    },
  }
}
