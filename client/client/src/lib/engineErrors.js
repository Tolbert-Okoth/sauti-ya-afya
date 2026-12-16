// Errors from the listening engine, kept apart from engine.js (no browser imports) so `npm test` can check them.

// kind: 'access' (the engine refused the clinic code), 'restarted' (the engine lost the job, usually a restart),
// 'unusable' (the recordings could not be used; problem says why and retake says to record again), 'other'.
export class EngineError extends Error {
  constructor(kind, message, { problem = null, retake = false, reason = null } = {}) {
    super(message);
    this.kind = kind;
    this.problem = problem;
    this.retake = retake;
    this.reason = reason;
  }
}

// A failed job's status -> EngineError. The engine sends reason ("unusable" / "not_chest" / ...), retake and problem.
export function jobError(status) {
  const retake = Boolean(status?.retake);
  const kind = retake ? 'unusable' : 'other';
  return new EngineError(kind, status?.error || 'The recordings could not be analysed.', {
    problem: status?.problem || (status?.reason === 'not_chest' ? 'not_chest' : retake ? 'unreadable' : null),
    retake,
    reason: status?.reason || null,
  });
}
