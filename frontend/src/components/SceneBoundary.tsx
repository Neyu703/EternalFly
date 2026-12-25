import { Component, type ReactNode } from "react";
import { useGLTF } from "@react-three/drei";
import "./SceneBoundary.css";

/** Whether this browser can create the WebGL 2 context the 3D views need. */
function hasWebGl2(): boolean {
  const context = document.createElement("canvas").getContext("webgl2");
  // Browsers allow only a few contexts at once, so the probe gives its own back.
  context?.getExtension("WEBGL_lose_context")?.loseContext();
  return context !== null;
}

type SceneBoundaryProps = { modelUrls: readonly string[]; children: ReactNode };

/** Keeps a 3D view that can't be shown (no WebGL, a model that didn't load) from taking the
 * rest of the page with it: shows why in its place, with a retry. */
export class SceneBoundary extends Component<SceneBoundaryProps, { hasFailed: boolean }> {
  state = { hasFailed: false };

  static getDerivedStateFromError() {
    return { hasFailed: true };
  }

  /** Forgets the models' cached failures, so the remounted view loads them again. */
  private retry = () => {
    this.props.modelUrls.forEach((url) => useGLTF.clear(url));
    this.setState({ hasFailed: false });
  };

  render() {
    if (!this.state.hasFailed) return this.props.children;
    const isSupported = hasWebGl2();
    return (
      <div className="scene-fallback" role="alert">
        <p className="scene-fallback-title">{isSupported ? "Couldn't load the 3D view" : "3D graphics are unavailable"}</p>
        <p className="scene-fallback-text">
          {isSupported
            ? "A 3D model didn't load. The simulation is not affected."
            : "This view needs WebGL 2, which is off or not supported in this browser. The simulation is not affected."}
        </p>
        <button className="button" onClick={this.retry}>
          Try again
        </button>
      </div>
    );
  }
}
