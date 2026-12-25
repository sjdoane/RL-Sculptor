import { Suspense, type ComponentProps } from "react";

import { lazyWithReload } from "@/components/lazyWithReload";
import { Icon } from "@/components/rs/icon";
import type WorldViewer3D from "@/components/WorldViewer3D";

/** Import the 3D viewer only through this file: it brings in three.js, which
 *  is about as large as the rest of the app. */
const loadViewer = () => import("@/components/WorldViewer3D");
const Viewer = lazyWithReload("3D viewer", loadViewer);

/** Start the download while the scene itself is still loading. A failure is
 *  reported when the viewer renders. */
export function preloadWorldViewer3D(): void {
  loadViewer().catch(() => undefined);
}

export default function WorldViewer3DLazy(
  props: ComponentProps<typeof WorldViewer3D>,
) {
  return (
    <Suspense
      fallback={
        <div
          className="rs-flex rs-gap-8 rs-sub"
          style={{
            height: props.height ?? 420, justifyContent: "center",
            borderRadius: 8, background: "var(--canvas-soft)",
          }}
        >
          <Icon name="loader" size={14} className="rs-spin" />
          Loading 3D viewer…
        </div>
      }
    >
      <Viewer {...props} />
    </Suspense>
  );
}
