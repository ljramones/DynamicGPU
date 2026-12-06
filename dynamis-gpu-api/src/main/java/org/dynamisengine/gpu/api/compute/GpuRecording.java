package org.dynamisengine.gpu.api.compute;

import org.dynamisengine.gpu.api.compute.kit.ReplayBounds;

/**
 * A command list recorded once and submitted many times ({@link GpuQueue#submit(GpuRecording)}), for work that
 * repeats with small changes, such as an LLM decode step or a per-frame compute pass. It is made by
 * {@link GpuCommandEncoder#record()}.
 * <p>
 * <b>What changes between runs:</b> a dispatch's parameter block ({@link #parameters}), a buffer binding
 * ({@link #bind}) and group counts ({@link #groups}). Each change is validated like the original dispatch. Dispatches
 * are numbered in recording order from 0.
 * <p>
 * <b>Rules.</b>
 * <ul>
 * <li>A recording holds no readbacks, so it can't contain downloads or {@code checkErrors}. Read results with a
 * separate encoder or by mapping. Uploads replay the bytes they recorded.</li>
 * <li>A recording runs once at a time: submitting it, changing it, or closing it waits for a run in flight.</li>
 * <li>It holds the buffers and pipelines it uses until it is closed, even if their handles are closed. They count
 * as in use, blocking host mapping, only while a run is in flight. Between runs the host may map an input buffer,
 * write it, and submit again.</li>
 * </ul>
 * The queue validates the final parameter block, buffer regions and group counts together before submitting an
 * edited recording. Kernels declare shape fields and their validator with
 * {@link org.dynamisengine.gpu.api.compute.kit.ParameterLayout#replayBounds}. A shape, binding or grid edit
 * requires a validator. Unchanged replays skip shape validation. Registered submission checks still run. Indirect dispatches keep their captured shape and
 * bindings because their actual group counts live in GPU memory.
 * <p>
 * Backends can keep their native state across runs: Vulkan keeps the command buffer, descriptor sets and staging,
 * and re-records only after a change.
 *
 * @since 1.5.0
 */
public interface GpuRecording extends AutoCloseable {
    /** Read-only check of the captured and final dispatch arguments. Return false when a new recording is needed.
     * Called on the queue's owner thread. Checks must not mutate the recording or submit work. */
    @FunctionalInterface
    interface SubmissionCheck {
        boolean valid(ReplayBounds.Arguments captured, ReplayBounds.Arguments current);
    }

    /** Add a check for a dispatch ordinal. All registered checks run before every submission, including
     * the first and unchanged replays. A failed check raises {@link ComputeException.Code#STALE_RECORDING}.
     * The queue and recording remain usable. */
    default GpuRecording checkOnSubmit(int dispatch, SubmissionCheck check) {
        throw new ComputeException(ComputeException.Code.UNSUPPORTED, "Recording submission checks are unsupported");
    }

    /** The number of dispatches recorded. */
    int dispatches();
    /** Replaces dispatch {@code dispatch}'s parameter block for later runs. */
    GpuRecording parameters(int dispatch, byte[] parameters);
    /** Binds {@code buffer} at {@code slot} of dispatch {@code dispatch} for later runs. */
    GpuRecording bind(int dispatch, int slot, GpuBuffer buffer);
    /** Replaces dispatch {@code dispatch}'s group counts for later runs. */
    GpuRecording groups(int dispatch, Dimensions groups);
    /**
     * The fence the next runs wait for before starting, replacing any recorded wait (null clears it). A timeline
     * value is passed once, so a recording that waits or signals is given new values before each run. @since 1.6.0
     */
    default GpuRecording waitFor(GpuFence fence, long value) { throw new ComputeException(ComputeException.Code.UNSUPPORTED, "fences are not supported here"); }
    /** The fence the next runs signal on completion, replacing any recorded signal (null clears it). @since 1.6.0 */
    default GpuRecording signal(GpuFence fence, long value) { throw new ComputeException(ComputeException.Code.UNSUPPORTED, "fences are not supported here"); }
    /** The name its encoder was given, or empty. @since 1.6.0 */
    default String name() { return ""; }
    /** The caller's tag (for example a prefix-cache domain), or null. @since 1.6.0 */
    default Object tag() { return null; }
    /** Sets the caller's tag. @since 1.6.0 */
    default GpuRecording tag(Object tag) { return this; }
    @Override void close();
}
