import { useEffect, useMemo, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, useGLTF } from "@react-three/drei";
import { Fly } from "./Fly";
import { Book, BOOK_MODEL_URL } from "./Book";
import { FitWidth } from "./FitWidth";
import { FlyShadow } from "./reading/FlyShadow";
import { samplePageSurface } from "./reading/pageSurface";
import { ReadingChoreography } from "./reading/ReadingChoreography";
import { BookLayout } from "./reading/readingLayout";
import { PageTextures, measurePageText } from "./reading/pageTextures";

// A long stall (tab in the background, debugger) must not fling the fly across the scene.
const MAX_FRAME_DELTA_SECONDS = 0.1;

// The narrow field of view makes the book fill most of the panel; on canvases narrower than
// MIN_ASPECT (phones) it widens so that the book and the fly stay inside.
const CAMERA_FOV = 39;
const MIN_ASPECT = 1.28;

/** What the reading scene animates from: the book's words, how far it has been read, whether
 * reading is paused, and how excited the fly currently is (arousal, 0..1). */
type ReadingInput = { words: readonly string[]; wordsRead: number; isPaused: boolean; arousal: number };

/** 3D panel: the fly reading its book — walking along the lines word by word, hopping to the
 * next line, and taking off while the page turns. Orbiting is limited to rotate and a bounded
 * zoom, so the scene can't be panned or zoomed out of view. */
export function FlyBookScene({ isShown, ...readingInput }: ReadingInput & { isShown: boolean }) {
  return (
    <Canvas camera={{ position: [0, 0.46, 1.17], fov: CAMERA_FOV }} frameloop={isShown ? "always" : "never"}>
      <FitWidth fov={CAMERA_FOV} minAspect={MIN_ASPECT} />
      <ambientLight intensity={1.8} />
      <directionalLight position={[2, 3, 2]} intensity={2.6} />
      <directionalLight position={[-2, -1, -2]} intensity={0.6} />
      <group position={[0, -0.3, 0.5]} scale={0.8}>
        <ReadingStage {...readingInput} />
      </group>
      <OrbitControls target={[0, -0.37, 0.4]} enablePan={false} minDistance={0.8} maxDistance={3.5} />
    </Canvas>
  );
}

/** Loads the book, learns its page surface, and advances the shared choreography once per frame
 * (at priority -1, i.e. before Book and Fly read it in their own frame callbacks). */
function ReadingStage({ words, wordsRead, isPaused, arousal }: ReadingInput) {
  const { scene: bookScene } = useGLTF(BOOK_MODEL_URL);
  const surface = useMemo(() => samplePageSurface(bookScene), [bookScene]);
  const [choreography] = useState(() => new ReadingChoreography());
  const [measure] = useState(measurePageText);
  const layout = useMemo(() => new BookLayout(words, measure), [words, measure]);
  const textures = useMemo(() => new PageTextures(layout), [layout]);
  useEffect(() => () => textures.dispose(), [textures]);

  useEffect(() => {
    choreography.setReadingInput(layout, wordsRead, isPaused, arousal);
  }, [choreography, layout, wordsRead, isPaused, arousal]);

  useFrame((_, delta) => choreography.update(Math.min(delta, MAX_FRAME_DELTA_SECONDS), surface), -1);

  return (
    <>
      <Book bookScene={bookScene} surface={surface} choreography={choreography} textures={textures} />
      <FlyShadow surface={surface} choreography={choreography} />
      <Fly choreography={choreography} />
    </>
  );
}
