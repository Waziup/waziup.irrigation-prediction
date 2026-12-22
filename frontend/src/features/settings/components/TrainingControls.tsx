import type {
  TrainingReadiness,
  TrainingState,
} from '../../../domain/training';
export function TrainingControls({
  plotName,
  readiness,
  dirty,
  saving,
  loading,
  error,
  state,
  onRetry,
  onStart,
  startPending,
  startError,
}: {
  plotName: string;
  readiness: TrainingReadiness | null;
  dirty: boolean;
  saving: boolean;
  loading: boolean;
  error: Error | null;
  state: TrainingState | undefined;
  onRetry: () => void;
  onStart: () => void;
  startPending: boolean;
  startError: Error | null;
}) {
  const finished = state?.status === 'finished' || state?.isTrainingFinished;
  const running = state?.currentlyTraining || state?.status === 'running';
  const unavailable =
    !readiness?.ready ||
    dirty ||
    saving ||
    loading ||
    !!error ||
    !state ||
    running ||
    startPending;
  return (
    <section
      className="flex min-w-0 flex-col gap-5 rounded-2xl border border-[#dfe5df] bg-white p-6 sm:flex-row sm:items-center sm:justify-between [&_p]:text-xs"
      aria-labelledby="settings-training-heading"
    >
      <div className="min-w-0">
        <span className="mb-2 block text-[11px] font-extrabold uppercase tracking-widest text-[#315f48]">
          Model training
        </span>
        <h2
          className="mb-3 text-base font-semibold"
          id="settings-training-heading"
        >
          Train {plotName}
        </h2>
        <div role="status" aria-live="polite">
          {dirty ? (
            <p className="my-3 leading-relaxed text-gray-600">
              Unsaved changes. Save all plot settings before training.
            </p>
          ) : !readiness ? null : !readiness.ready ? (
            <p className="my-3 leading-relaxed text-gray-600">
              Setup incomplete:{' '}
              {readiness.missing.join(', ') || 'check saved settings'}.
            </p>
          ) : null}
          {loading && (
            <p className="my-3 leading-relaxed text-gray-600">
              Checking training status…
            </p>
          )}
          {running ? (
            <p className="my-3 leading-relaxed text-gray-600">
              Training runs in the background. It starts by itself after the
              settings are saved and after the app restarts. It can take a
              while; predictions appear on the plot page when it finishes. You
              can leave this page.
            </p>
          ) : (
            state &&
            state.status !== 'idle' &&
            state.status !== 'finished' && (
              <p className="my-3 leading-relaxed text-gray-600">
                {state.status === 'waiting_for_data'
                  ? 'Waiting for enough usable sensor history.'
                  : `Training status: ${state.status}.`}
              </p>
            )
          )}
          {!running && state?.status === 'finished' && (
            <p className="my-3 leading-relaxed text-gray-600">
              {state.recommendationAvailable
                ? 'Training finished; a recommendation is available.'
                : 'Training finished; recommendation is currently unavailable.'}{' '}
              The model is retrained automatically on schedule. Retraining now
              replaces it; predictions return when it finishes.
            </p>
          )}
        </div>
        {state?.error && (
          <p className="my-3 leading-relaxed text-gray-600" role="alert">
            {state.error}
          </p>
        )}
        {state?.recommendationError && (
          <p className="my-3 leading-relaxed text-gray-600" role="alert">
            {state.recommendationError}
          </p>
        )}
        {error && (
          <p className="my-3 leading-relaxed text-gray-600" role="alert">
            {error.message}
          </p>
        )}
        {startError && (
          <p className="my-3 leading-relaxed text-gray-600" role="alert">
            Training could not be confirmed: {startError.message}.
          </p>
        )}
      </div>
      <div className="flex shrink-0 flex-wrap gap-3">
        <button
          className="inline-flex min-h-11 cursor-pointer items-center gap-2 rounded-md border border-[#365e46] px-4 py-2.5 disabled:cursor-default disabled:opacity-55 bg-[#f5f9f3] text-[#315f48] hover:bg-[#e8f5e6]"
          type="button"
          disabled={!!unavailable}
          aria-busy={running || startPending}
          onClick={() => {
            if (
              finished &&
              !window.confirm(
                `${plotName} is already trained and is retrained automatically, so this is not needed.\n\n` +
                  'Retrain now anyway? Predictions are unavailable until the new model is ready.',
              )
            )
              return;
            onStart();
          }}
        >
          {(running || startPending) && (
            <span
              aria-hidden="true"
              className="size-4 animate-spin rounded-full border-2 border-current border-t-transparent"
            />
          )}
          {startPending
            ? 'Starting training…'
            : running
              ? 'Training in background…'
              : finished
                ? `Retrain ${plotName}`
                : state?.status === 'error' ||
                    state?.status === 'waiting_for_data'
                  ? 'Train again'
                  : `Train ${plotName}`}
        </button>
        {(error || startError) && (
          <button
            className="min-h-11 cursor-pointer rounded-md border border-[#365e46] px-4 py-2.5 disabled:cursor-default disabled:opacity-55 bg-[#f5f9f3] text-[#315f48] hover:bg-[#e8f5e6]"
            type="button"
            disabled={loading || startPending}
            onClick={onRetry}
          >
            Refresh training status
          </button>
        )}
      </div>
    </section>
  );
}
