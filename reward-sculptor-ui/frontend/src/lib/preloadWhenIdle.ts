/** Quietly load `parts` (files that are not in the first download), so that the
 *  first click on one does not wait and a lost connection cannot take it away.
 *  One part at a time, and only while the page itself has nothing to load.
 *
 *  A failure is silent and stops the queue. The part is requested again when
 *  it is needed, and `lazyWithReload` reports it if that fails too.
 *
 *  `parts` may grow while this runs: a loaded part can bring parts of its own. */
export function preloadWhenIdle(
  parts: Array<() => Promise<unknown>>,
  isBusy: () => boolean,
): void {
  const { connection } = navigator as { connection?: { saveData?: boolean } };
  if (connection?.saveData) return;

  // Safari has no requestIdleCallback.
  const whenIdle = (run: () => void) =>
    window.requestIdleCallback ? window.requestIdleCallback(run) : window.setTimeout(run, 50);
  let quietChecks = 0;
  const check = () => {
    quietChecks = isBusy() ? 0 : quietChecks + 1;
    // One answer often leads to the next request, so a single gap is not enough.
    if (quietChecks < 3) window.setTimeout(() => whenIdle(check), 200);
    else parts.shift()?.().then(() => whenIdle(check), () => undefined);
  };
  window.setTimeout(() => whenIdle(check), 200);
}
