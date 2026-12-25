import * as THREE from "three";
import { BookLayout } from "./readingLayout";
import { pageHeightAt, type PageSurface } from "./pageSurface";
import { FLY_SCALE } from "./flySize";
import { PREFERS_REDUCED_MOTION } from "../../utils/motion";
import { clamp, clamp01, damp, dampAngle, easeInOutSine, lerp, shortestAngle, smoothstep } from "../../utils/math";

// The fly stands with its head at the start of the word it reads, its body over the words
// already read; this is how far its head reaches ahead of where it stands.
const HEAD_REACH_X = 7.5 * FLY_SCALE;
const STANDING_CLEARANCE = 0.002;

// Weight of each new word advance in the running reading-speed averages.
const SPEED_SMOOTHING = 0.3;

// Reading cursor: glides through newly arrived words (at speed the backend sends several
// per message) instead of jumping, and never passes the word being read.
const CURSOR_MIN_WORDS_PER_SECOND = 10;
const CURSOR_PACE_HEADROOM = 1.3;
const CURSOR_CATCH_UP_RATE = 6;

// Pace thresholds in words per second. Below AIRBORNE the fly walks the lines (with
// hysteresis, so it doesn't flicker between walking and flying) and above it skims them.
// From SCAN_START it increasingly scans whole lines, drifting out to the watch point and
// following more loosely, until at SCAN_FULL it watches the pages riffle from there.
const AIRBORNE_ENTER_WORDS_PER_SECOND = 5;
const AIRBORNE_LEAVE_WORDS_PER_SECOND = 3.5;
const SCAN_START_WORDS_PER_SECOND = 15;
const SCAN_FULL_WORDS_PER_SECOND = 40;
const SCAN_SMOOTHING_RATE = 1.5;

// Motion tuning. Springs are critically damped; frequencies in rad/s.
const WALK_SPRING_FREQUENCY = 10;
const SKIM_SPRING_FREQUENCY = 20;
const ESCAPE_SPRING_FREQUENCY = 8;
const WATCH_SPRING_FREQUENCY = 3;
const WATCH_FLIGHT_SPRING_FREQUENCY = 4;
const HOP_MIN_DISTANCE = 7 * FLY_SCALE;
const SKIM_HEIGHT = 3.5 * FLY_SCALE;
// The smaller the fly, the more steps it takes over the same stretch.
const GAIT_CYCLES_PER_UNIT = 0.54 / FLY_SCALE;
const MAX_SPRING_STEP_SECONDS = 1 / 120;
const HIGHLIGHT_FADE_RATE = 18;
// The watch point: hovering in front of the book, level with the reading along the lines
// and clear of any turning sheet. The fly waits there while a page turns, and reads from
// there once single words go by too fast.
const WATCH_HEIGHT = 0.16;
const WATCH_DEPTH_Z = 0.38;
// Out there it is closer to the camera, so it follows the lines less far to the sides.
const WATCH_MAX_X = 0.3;
// The watch point drifts on three slow, unrelated sines (rad/s and page units per axis),
// so the hovering fly never freezes mid-air.
const WATCH_DRIFT_X_RATE = 0.9;
const WATCH_DRIFT_X = 0.03;
const WATCH_DRIFT_Y_RATE = 1.7;
const WATCH_DRIFT_Y = 0.015;
const WATCH_DRIFT_Z_RATE = 1.3;
const WATCH_DRIFT_Z = 0.02;
// Skimming bobs gently up and down over the words.
const SKIM_BOB_RATE = 2.3;
const SKIM_BOB_HEIGHT = 0.6 * FLY_SCALE;
// Hops take longer and arc higher the further they go.
const HOP_BASE_SECONDS = 0.26;
const HOP_SECONDS_PER_UNIT = 0.9;
const HOP_BASE_HEIGHT = 1.75 * FLY_SCALE;
const HOP_HEIGHT_PER_UNIT = 0.22;

// Body attitude: exponential rates (1/s) at which each part eases to its target.
const AIRBORNE_BLEND_RATE = 10;
const HEADING_TURN_RATE = 5;
const PITCH_EASE_RATE = 8;
const ROLL_EASE_RATE = 8;
const STRIDE_EASE_RATE = 10;
const WING_ENERGY_EASE_RATE = 6;
// Heading only follows the travel direction above this speed, so a nearly still fly
// doesn't spin around.
const WATCH_HEADING_MIN_SPEED = 0.12;
// The page slope is read this far ahead of and behind the fly.
const PITCH_PROBE_DISTANCE = 4.7 * FLY_SCALE;
// In flight the body noses up when climbing and down when speeding forward.
const CLIMB_PITCH_GAIN = 1.4;
const FORWARD_PITCH_GAIN = 0.8;
const MAX_PITCH = 0.6;
// Aloft it banks into turns; on foot it sways with its steps.
const BANK_PER_YAW_RATE = 0.12;
const MAX_BANK = 0.5;
const WALK_SWAY = 0.04;
// Walking speed at which the legs take full strides.
const FULL_STRIDE_SPEED = 3.5 * FLY_SCALE;
// Wing energy (0..1): a slight flutter while paused, more at rest the more aroused the
// fly is, full in flight; capped for reduced motion. Beat rate grows with the energy.
const PAUSED_WING_ENERGY = 0.02;
const RESTING_WING_ENERGY = 0.08;
const AROUSAL_WING_ENERGY_GAIN = 0.45;
const REDUCED_MOTION_WING_ENERGY = 0.3;
const WING_BEAT_BASE_HZ = 2.5;
const WING_BEAT_GAIN_HZ = 15;

// Page turns: unhurried at a reading pace, at speed never longer than a fixed share of
// the time a spread takes to read, so turning keeps up with the reading.
const TAKEOFF_LEAD_SECONDS = 0.3;
const BASE_FLIP_SECONDS = 1.6;
const MIN_FLIP_SECONDS = 0.25;
const FLIP_SHARE_OF_SPREAD = 0.25;
const MAX_FLIP_BACKLOG = 2;

/** A page being turned: the right page of fromSpread swings over to become the left page
 * of fromSpread + 1. lead is the takeoff time before the sheet starts moving. */
export type PageFlip = { fromSpread: number; elapsed: number; lead: number; duration: number };

type Hop = { from: THREE.Vector3; to: THREE.Vector3; elapsed: number; duration: number; height: number };

/** Why the fly is in the air: reading on the wing at speed, or waiting at the watch point
 * while a page turns under a walking reader. */
type Flight = "reading" | "watch";

const springTarget = new THREE.Vector3();
const skimTarget = new THREE.Vector3();
const targetVelocity = new THREE.Vector3();
const springAcceleration = new THREE.Vector3();
const velocityError = new THREE.Vector3();
const previousPosition = new THREE.Vector3();
const NO_VELOCITY = new THREE.Vector3();

/**
 * Motion model for the reading scene, advanced once per frame: turns the simulation's
 * word count into where the fly stands, walks, hops and flies, how its legs and wings
 * move, which spread the book shows, how far the current page turn is, and where the
 * reading highlight sits. Everything follows a reading cursor that glides through the
 * words as they arrive, and adapts to the pace: at speed the fly reads on the wing and
 * page turns shorten, so the scene keeps up with any reading speed. Book and Fly only
 * read this state; nothing here renders.
 */
export class ReadingChoreography {
    displayedSpread = 0;
    flip: PageFlip | null = null;

    readonly flyPosition = new THREE.Vector3();
    readonly flyVelocity = new THREE.Vector3();
    /** Facing in the page plane, radians from +x (the reading direction) toward +z. */
    flyHeading = 0;
    bodyPitch = 0;
    bodyRoll = 0;
    gaitPhase = 0;
    legStride = 0;
    airborneAmount = 0;
    wingEnergy = 0;
    wingPhase = 0;

    readonly highlightCenter = new THREE.Vector3();
    highlightWidth = 0;
    highlightOpacity = 0;

    private book = new BookLayout([], () => 0);
    private isNewBook = false;
    private wordsRead = 0;
    private isPaused = false;
    private arousal = 0;
    /** The word index being read as the scene shows it, fractional while gliding on. */
    private readingCursor = 0;
    /** Words per second while reading, 0 while paused. */
    private pace = 0;
    private isReadingOnTheWing = false;
    /** 0 = following word by word, 1 = scanning whole lines from the watch point. */
    private scanAmount = 0;
    private hop: Hop | null = null;
    private flight: Flight | null = null;
    private isPlaced = false;
    private wordsPerSecond = 0;
    private averageWordsPerChange = 0;
    private averageSecondsPerChange = 0;
    private lastWordsRead: number | null = null;
    private lastWordChangeTime = 0;
    private elapsedTime = 0;

    /** Latest simulation input; takes effect on the next update. */
    setReadingInput(book: BookLayout, wordsRead: number, isPaused: boolean, arousal: number): void {
        if (book !== this.book) {
            this.book = book;
            this.isNewBook = true;
        }
        this.wordsRead = wordsRead;
        this.isPaused = isPaused;
        this.arousal = clamp01(arousal);
    }

    /** Linear 0..1 progress of the current page turn's sheet (0 while none is turning);
     * the sheet eases it per row so one corner can lead. */
    get flipProgress(): number {
        if (!this.flip) return 0;
        if (this.flip.duration === 0) return 1;
        return clamp01((this.flip.elapsed - this.flip.lead) / this.flip.duration);
    }

    /** Advances the whole scene by delta seconds. */
    update(delta: number, surface: PageSurface): void {
        this.elapsedTime += delta;
        if (this.isNewBook) this.openBook();
        this.trackReadingSpeed();
        this.advanceReadingCursor(delta);
        this.updatePace(delta);
        this.advancePageFlips(delta);

        const isTurning = this.flip !== null || this.displayedSpread < this.cursorSpread();
        this.moveFly(delta, isTurning, surface);
        this.orientFly(delta, surface);
        this.animateLimbs(delta);
        this.moveHighlight(delta, isTurning, surface);
    }

    /** Opens a new book at the word being read, without turning pages to get there. */
    private openBook(): void {
        this.isNewBook = false;
        this.lastWordsRead = null;
        this.averageWordsPerChange = 0;
        this.averageSecondsPerChange = 0;
        this.lastWordChangeTime = this.elapsedTime;
        this.readingCursor = this.currentWordIndex();
        this.displayedSpread = this.cursorSpread();
        this.flip = null;
        this.hop = null;
    }

    /** Index of the word being read right now (wordsRead counts it as already read). */
    private currentWordIndex(): number {
        return Math.max(0, this.wordsRead - 1);
    }

    /** The spread the reading cursor is on. */
    private cursorSpread(): number {
        return this.book.positionOf(this.readingCursor).spreadIndex;
    }

    /** Words per second, which sets the pace of everything else: recent word advances over
     * the time they took (a ratio of averages, so bursty arrivals don't inflate it), falling
     * off once no new word has come for longer than usual. */
    private trackReadingSpeed(): void {
        const wordsAdvanced = this.wordsRead - (this.lastWordsRead ?? this.wordsRead);
        this.lastWordsRead = this.wordsRead;
        if (isLeap(wordsAdvanced, this.book.wordsPerSpread)) {
            // Restart, new book or a leap (e.g. reconnecting mid-book): start measuring afresh.
            this.averageWordsPerChange = 0;
            this.averageSecondsPerChange = 0;
            this.lastWordChangeTime = this.elapsedTime;
        } else if (wordsAdvanced > 0) {
            const secondsTaken = this.elapsedTime - this.lastWordChangeTime;
            this.averageWordsPerChange += (wordsAdvanced - this.averageWordsPerChange) * SPEED_SMOOTHING;
            this.averageSecondsPerChange += (secondsTaken - this.averageSecondsPerChange) * SPEED_SMOOTHING;
            this.lastWordChangeTime = this.elapsedTime;
        }
        const secondsSinceLastChange = this.elapsedTime - this.lastWordChangeTime;
        this.wordsPerSecond =
            this.averageWordsPerChange / Math.max(this.averageSecondsPerChange, secondsSinceLastChange, 1e-3);
    }

    /** Glides the reading cursor on toward the word being read: at least as fast as words
     * arrive, faster the further it trails, never past it. Jumps on a restart or new book,
     * and on a leap of more than a spread (e.g. after the tab was in the background). */
    private advanceReadingCursor(delta: number): void {
        const targetIndex = this.currentWordIndex();
        const gap = targetIndex - this.readingCursor;
        if (isLeap(gap, this.book.wordsPerSpread)) {
            this.readingCursor = targetIndex;
            return;
        }
        const glideSpeed = Math.max(
            CURSOR_MIN_WORDS_PER_SECOND,
            this.wordsPerSecond * CURSOR_PACE_HEADROOM,
            gap * CURSOR_CATCH_UP_RATE,
        );
        this.readingCursor = Math.min(targetIndex, this.readingCursor + glideSpeed * delta);
    }

    /** Sets how the fly reads at the current pace: on foot or on the wing, and how far it
     * has moved from following single words toward scanning whole lines. */
    private updatePace(delta: number): void {
        this.pace = this.isPaused ? 0 : this.wordsPerSecond;
        if (this.pace > AIRBORNE_ENTER_WORDS_PER_SECOND) this.isReadingOnTheWing = true;
        else if (this.pace < AIRBORNE_LEAVE_WORDS_PER_SECOND) this.isReadingOnTheWing = false;
        const targetScan = smoothstep(SCAN_START_WORDS_PER_SECOND, SCAN_FULL_WORDS_PER_SECOND, this.pace);
        this.scanAmount = damp(this.scanAmount, targetScan, SCAN_SMOOTHING_RATE, delta);
    }

    /** Turns one page at a time toward the cursor's spread, faster when behind. */
    private advancePageFlips(delta: number): void {
        const targetSpread = this.cursorSpread();
        if (targetSpread < this.displayedSpread) {
            // New book or restart: jump straight back instead of turning pages backwards.
            this.displayedSpread = targetSpread;
            this.flip = null;
        } else if (targetSpread - this.displayedSpread > MAX_FLIP_BACKLOG) {
            // Reading outpaces even rushed page turns: skip ahead to keep up.
            this.displayedSpread = targetSpread - MAX_FLIP_BACKLOG;
            this.flip = null;
        }
        if (!this.flip && this.displayedSpread < targetSpread) {
            const backlog = targetSpread - this.displayedSpread;
            // The sheet waits for a fly on or low over the page to get out of its way; one
            // already out at the watch point needs no head start.
            const takeoffLead = TAKEOFF_LEAD_SECONDS * (1 - this.scanAmount);
            this.flip = {
                fromSpread: this.displayedSpread,
                elapsed: 0,
                lead: PREFERS_REDUCED_MOTION || backlog > 1 ? 0 : takeoffLead,
                duration: PREFERS_REDUCED_MOTION ? 0 : Math.max(MIN_FLIP_SECONDS, this.flipSeconds() / backlog),
            };
        }
        if (this.flip) {
            this.flip.elapsed += delta;
            if (this.flip.elapsed >= this.flip.lead + this.flip.duration) {
                this.displayedSpread = this.flip.fromSpread + 1;
                this.flip = null;
            }
        }
    }

    /** How long a page turn takes: unhurried while reading slowly, at speed a fixed share
     * of the time the spread takes to read. */
    private flipSeconds(): number {
        const spreadSeconds = this.book.wordsPerSpread / Math.max(this.pace, 1e-3);
        return clamp(spreadSeconds * FLIP_SHARE_OF_SPREAD, MIN_FLIP_SECONDS, BASE_FLIP_SECONDS);
    }

    /** Moves the fly: reading on the wing at speed; otherwise on foot at the current word,
     * or waiting at the watch point while a page turns. */
    private moveFly(delta: number, isTurning: boolean, surface: PageSurface): void {
        const readingSpot = this.readingSpotAt(this.readingCursor, surface);
        if (!this.isPlaced) {
            this.flyPosition.copy(readingSpot);
            this.isPlaced = true;
        }
        if (this.isReadingOnTheWing) {
            this.hop = null;
            this.flight = "reading";
            this.flyAlongReading(delta, readingSpot, isTurning);
        } else if (isTurning) {
            this.hop = null;
            this.flight = "watch";
            this.stepSpring(this.watchPoint(readingSpot), NO_VELOCITY, WATCH_FLIGHT_SPRING_FREQUENCY, delta);
        } else {
            this.walkAlongReading(delta, readingSpot, surface);
        }
    }

    /** Where the fly stands to read the word at a (fractional) word index. */
    private readingSpotAt(wordIndex: number, surface: PageSurface): THREE.Vector3 {
        const word = this.book.wordBoxAtIndex(wordIndex);
        return standingSpot(word.centerX - word.width / 2 - HEAD_REACH_X, word.centerZ, surface);
    }

    /** On foot: walks along the line in step with the reading, and hops to the next line or
     * page (or down from a flight) to where the reading will be when it lands. */
    private walkAlongReading(delta: number, readingSpot: THREE.Vector3, surface: PageSurface): void {
        const isLanding = this.flight !== null;
        this.flight = null;
        if (this.hop) {
            this.advanceHop(delta);
            return;
        }
        const distance = Math.hypot(this.flyPosition.x - readingSpot.x, this.flyPosition.z - readingSpot.z);
        if (isLanding || distance > HOP_MIN_DISTANCE) {
            this.startHop(surface);
            return;
        }
        this.stepSpring(readingSpot, targetVelocity.set(this.lineGlideSpeed(), 0, 0), WALK_SPRING_FREQUENCY, delta);
        // On foot the page carries the fly: stick to the surface, no vertical momentum.
        this.flyPosition.y = standingSpot(this.flyPosition.x, this.flyPosition.z, surface).y;
        this.flyVelocity.y = 0;
    }

    /** On the wing: skims low over the word being read and, as the pace grows, drifts out
     * to the watch point and follows ever more loosely; ducks out there whenever a page
     * turns, clear of the sweeping sheet. */
    private flyAlongReading(delta: number, readingSpot: THREE.Vector3, isTurning: boolean): void {
        const watchAmount = isTurning ? 1 : this.scanAmount;
        const bob = Math.sin(this.elapsedTime * SKIM_BOB_RATE) * SKIM_BOB_HEIGHT;
        skimTarget.set(readingSpot.x, readingSpot.y + SKIM_HEIGHT + bob, readingSpot.z);
        const target = this.watchPoint(readingSpot).lerp(skimTarget, 1 - watchAmount);
        targetVelocity.set(this.lineGlideSpeed() * (1 - watchAmount), 0, 0);
        const baseFrequency = isTurning ? ESCAPE_SPRING_FREQUENCY : SKIM_SPRING_FREQUENCY;
        this.stepSpring(target, targetVelocity, lerp(baseFrequency, WATCH_SPRING_FREQUENCY, this.scanAmount), delta);
    }

    /** How fast (page units per second) the reading moves along the current line; zero on
     * a line's last word, from where it jumps to the next line instead. */
    private lineGlideSpeed(): number {
        return this.pace * this.book.wordPitchAt(this.readingCursor);
    }

    /** The watch point level with readingSpot, drifting gently so the fly never freezes
     * mid-air. */
    private watchPoint(readingSpot: THREE.Vector3): THREE.Vector3 {
        const time = this.elapsedTime;
        return springTarget.set(
            clamp(readingSpot.x, -WATCH_MAX_X, WATCH_MAX_X) + Math.sin(time * WATCH_DRIFT_X_RATE) * WATCH_DRIFT_X,
            WATCH_HEIGHT + Math.sin(time * WATCH_DRIFT_Y_RATE) * WATCH_DRIFT_Y,
            WATCH_DEPTH_Z + Math.sin(time * WATCH_DRIFT_Z_RATE) * WATCH_DRIFT_Z,
        );
    }

    /** Starts a jump along an arc (line breaks, page changes, landings), aimed at where the
     * reading will be when the fly comes down so it doesn't land behind. */
    private startHop(surface: PageSurface): void {
        const roughDuration = hopDuration(this.flyPosition.distanceTo(this.readingSpotAt(this.readingCursor, surface)));
        const landing = this.readingSpotAt(this.cursorAfter(roughDuration), surface);
        if (PREFERS_REDUCED_MOTION) {
            this.flyPosition.copy(landing);
            this.flyVelocity.set(0, 0, 0);
            return;
        }
        const distance = this.flyPosition.distanceTo(landing);
        this.hop = {
            from: this.flyPosition.clone(),
            to: landing,
            elapsed: 0,
            duration: hopDuration(distance),
            height: HOP_BASE_HEIGHT + distance * HOP_HEIGHT_PER_UNIT,
        };
    }

    /** The reading cursor `seconds` from now at the current pace, kept on its line (the
     * reading jumps to the next line from there). */
    private cursorAfter(seconds: number): number {
        return Math.min(this.readingCursor + this.pace * seconds, this.book.lineEndIndex(this.readingCursor));
    }

    /** Moves along the current hop's arc and derives velocity from the movement. */
    private advanceHop(delta: number): void {
        const hop = this.hop!;
        hop.elapsed += delta;
        const progress = clamp01(hop.elapsed / hop.duration);
        previousPosition.copy(this.flyPosition);
        this.flyPosition.lerpVectors(hop.from, hop.to, easeInOutSine(progress));
        this.flyPosition.y += Math.sin(Math.PI * progress) * hop.height;
        this.flyVelocity.subVectors(this.flyPosition, previousPosition).divideScalar(Math.max(delta, 1e-4));
        if (progress >= 1) this.hop = null;
    }

    /** Critically damped spring step toward a target moving at `velocity`; feeding that
     * motion forward keeps the fly level with a gliding target instead of trailing it.
     * Sub-stepped for stability. */
    private stepSpring(target: THREE.Vector3, velocity: THREE.Vector3, frequency: number, delta: number): void {
        let remaining = delta;
        while (remaining > 0) {
            const step = Math.min(remaining, MAX_SPRING_STEP_SECONDS);
            velocityError.subVectors(velocity, this.flyVelocity);
            springAcceleration
                .subVectors(target, this.flyPosition)
                .multiplyScalar(frequency * frequency)
                .addScaledVector(velocityError, 2 * frequency);
            this.flyVelocity.addScaledVector(springAcceleration, step);
            this.flyPosition.addScaledVector(this.flyVelocity, step);
            remaining -= step;
        }
    }

    /** Faces the reading direction while reading and the travel direction on the way to
     * the watch point; follows the page's slope on foot, noses into the motion and banks
     * into turns aloft. */
    private orientFly(delta: number, surface: PageSurface): void {
        this.airborneAmount = damp(this.airborneAmount, this.isAirborne ? 1 : 0, AIRBORNE_BLEND_RATE, delta);

        const desiredHeading =
            this.flight === "watch" && horizontalSpeedOf(this.flyVelocity) > WATCH_HEADING_MIN_SPEED
                ? Math.atan2(this.flyVelocity.z, this.flyVelocity.x)
                : 0;
        const previousHeading = this.flyHeading;
        this.flyHeading = dampAngle(this.flyHeading, desiredHeading, HEADING_TURN_RATE, delta);
        const yawRate = shortestAngle(this.flyHeading - previousHeading) / Math.max(delta, 1e-4);

        const headingX = Math.cos(this.flyHeading);
        const headingZ = Math.sin(this.flyHeading);
        const probeX = headingX * PITCH_PROBE_DISTANCE;
        const probeZ = headingZ * PITCH_PROBE_DISTANCE;
        const surfaceAhead = pageHeightAt(surface, this.flyPosition.x + probeX, this.flyPosition.z + probeZ);
        const surfaceBehind = pageHeightAt(surface, this.flyPosition.x - probeX, this.flyPosition.z - probeZ);
        const surfacePitch = Math.atan2(surfaceAhead - surfaceBehind, 2 * PITCH_PROBE_DISTANCE);
        const forwardSpeed = this.flyVelocity.x * headingX + this.flyVelocity.z * headingZ;
        const flightPitch = this.flyVelocity.y * CLIMB_PITCH_GAIN - forwardSpeed * FORWARD_PITCH_GAIN;
        const targetPitch = clamp(lerp(surfacePitch, flightPitch, this.airborneAmount), -MAX_PITCH, MAX_PITCH);
        this.bodyPitch = damp(this.bodyPitch, targetPitch, PITCH_EASE_RATE, delta);

        const bankRoll = clamp(-yawRate * BANK_PER_YAW_RATE, -MAX_BANK, MAX_BANK) * this.airborneAmount;
        const walkSway = WALK_SWAY * this.legStride * Math.sin(this.gaitPhase);
        this.bodyRoll = damp(this.bodyRoll, bankRoll + walkSway, ROLL_EASE_RATE, delta);
    }

    /** Whether the fly is off the page: flying or mid-hop. */
    private get isAirborne(): boolean {
        return this.flight !== null || this.hop !== null;
    }

    /** Leg gait from walking speed; wing energy from flight, excitement (arousal) and pause. */
    private animateLimbs(delta: number): void {
        const horizontalSpeed = horizontalSpeedOf(this.flyVelocity);
        const isAirborne = this.isAirborne;
        const targetStride = isAirborne ? 0 : clamp01(horizontalSpeed / FULL_STRIDE_SPEED);
        this.legStride = damp(this.legStride, targetStride, STRIDE_EASE_RATE, delta);
        if (!isAirborne) this.gaitPhase += horizontalSpeed * GAIT_CYCLES_PER_UNIT * Math.PI * 2 * delta;

        const restingEnergy = this.isPaused ? PAUSED_WING_ENERGY : RESTING_WING_ENERGY + AROUSAL_WING_ENERGY_GAIN * this.arousal;
        const targetEnergy = Math.min(isAirborne ? 1 : restingEnergy, PREFERS_REDUCED_MOTION ? REDUCED_MOTION_WING_ENERGY : 1);
        this.wingEnergy = damp(this.wingEnergy, targetEnergy, WING_ENERGY_EASE_RATE, delta);
        this.wingPhase += Math.PI * 2 * (WING_BEAT_BASE_HZ + WING_BEAT_GAIN_HZ * this.wingEnergy) * delta;
    }

    /** Lays the highlighter under the word the cursor is on, widening it to the whole line
     * as the pace outruns single words; fades it out while a page turns. */
    private moveHighlight(delta: number, isTurning: boolean, surface: PageSurface): void {
        const word = this.book.wordBoxAtIndex(this.readingCursor);
        const line = this.book.lineBoxAtIndex(this.readingCursor);
        const centerX = lerp(word.centerX, line.centerX, this.scanAmount);
        this.highlightCenter.set(centerX, surface.heightAt(centerX, word.centerZ), word.centerZ);
        this.highlightWidth = lerp(word.width, line.width, this.scanAmount);
        const isHidden = isTurning || word.width === 0;
        this.highlightOpacity = damp(this.highlightOpacity, isHidden ? 0 : 1, HIGHLIGHT_FADE_RATE, delta);
    }
}

/** A point standing on the page surface at (x, z). */
function standingSpot(x: number, z: number, surface: PageSurface): THREE.Vector3 {
    return new THREE.Vector3(x, pageHeightAt(surface, x, z) + STANDING_CLEARANCE, z);
}

/** How long a hop covering `distance` takes. */
function hopDuration(distance: number): number {
    return HOP_BASE_SECONDS + distance * HOP_SECONDS_PER_UNIT;
}

/** Speed in the page plane (ignoring climbing and sinking). */
function horizontalSpeedOf(velocity: THREE.Vector3): number {
    return Math.hypot(velocity.x, velocity.z);
}

/** Whether a jump of wordDelta words in the reading is a leap rather than reading on: going
 * back (a restart or new book) or more than a spread ahead (e.g. reconnecting mid-book). */
function isLeap(wordDelta: number, wordsPerSpread: number): boolean {
    return wordDelta < 0 || wordDelta > wordsPerSpread;
}
