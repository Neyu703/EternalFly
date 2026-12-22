import { useLayoutEffect } from "react";
import { useThree } from "@react-three/fiber";
import { MathUtils, PerspectiveCamera } from "three";

/** Widens the camera's vertical field of view on canvases narrower than minAspect (phones
 * held upright), so the model is never cut off at the sides. */
export function FitWidth({ fov, minAspect }: { fov: number; minAspect: number }) {
  const get = useThree((state) => state.get);
  const aspect = useThree((state) => state.size.width / Math.max(state.size.height, 1));

  useLayoutEffect(() => {
    const { camera } = get();
    if (!(camera instanceof PerspectiveCamera) || aspect <= 0) return;
    const halfHeight = Math.tan(MathUtils.degToRad(fov) / 2) * Math.max(1, minAspect / aspect);
    camera.fov = MathUtils.radToDeg(2 * Math.atan(halfHeight));
    camera.updateProjectionMatrix();
  }, [get, aspect, fov, minAspect]);

  return null;
}
