import { lazy, type ComponentType, type LazyExoticComponent } from "react";

import { Icon } from "@/components/rs/icon";
import { Btn } from "@/components/rs/primitives";

/** The loader of every part made below, for `preloadWhenIdle`. */
export const lazyParts: Array<() => Promise<unknown>> = [];

/** `React.lazy` with a local error state.
 *
 *  A separate file can fail to load: the connection dropped, or a new deploy
 *  removed it. Plain `lazy` then throws, and AppErrorBoundary replaces the
 *  whole workspace. Here only the missing part becomes a message with a
 *  reload button. It reloads and does not just try again, because after a
 *  deploy the old file is gone for good.
 *
 *  Errors thrown by the loaded component still reach the error boundary. */
export function lazyWithReload<T extends ComponentType<any>>(
  what: string,
  load: () => Promise<{ default: T }>,
): LazyExoticComponent<T> {
  lazyParts.push(load);
  return lazy(() =>
    load().catch((error: unknown) => {
      console.error(`Could not load the ${what}`, error);
      const Failed: ComponentType = () => <LoadFailed what={what} />;
      return { default: Failed as T };
    }),
  );
}

function LoadFailed({ what }: { what: string }) {
  return (
    <div className="rs-banner err" role="alert" style={{ margin: 8 }}>
      <Icon name="alert-triangle" size={17} />
      <span className="rs-grow">
        <b>Could not load the {what}.</b> The connection dropped, or the app
        was updated since you opened it. Reload the page to try again.
        Anything you have not saved will be lost.
      </span>
      <Btn size="sm" icon="refresh-cw" onClick={() => window.location.reload()}>
        Reload page
      </Btn>
    </div>
  );
}
