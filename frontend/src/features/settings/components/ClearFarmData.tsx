import { useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useNavigate } from 'react-router';
import { apiClient } from '../../../api/client';
import { object, integer, member } from '../../../api/validation';
import { farmSetupApi } from '../../farm-setup/api/farmSetupApi';
import { setupKey } from '../../farm-setup/types';

export function ClearFarmData({
  farmName,
  revision,
  disabled = false,
}: {
  farmName: string;
  revision: number;
  disabled?: boolean;
}) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const dialog = useRef<HTMLDialogElement>(null);
  const lock = useRef(false);
  const [confirmation, setConfirmation] = useState('');
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const expected = `CLEAR ${farmName}`;
  async function clear() {
    if (lock.current || disabled || confirmation !== expected) return;
    lock.current = true;
    setPending(true);
    setError('');
    try {
      await client.cancelQueries();
      await apiClient.json(
        'clearFarmData',
        (value) => {
          const result = object(value);
          member(result.status, ['cleared']);
          const next = integer(result.registry_revision);
          if (next <= revision)
            throw new Error('Farm reset could not be confirmed.');
          return next;
        },
        {
          method: 'POST',
          jsonBody: { registry_revision: revision, confirmation },
        },
      );
      const installation = await farmSetupApi.load();
      if (installation.state !== 'empty')
        throw new Error(
          'Farm reset could not be confirmed. Reload before trying again.',
        );
      client.clear();
      client.setQueryData(setupKey, installation);
      navigate('/setup', { replace: true });
    } catch (cause) {
      // A lost response may follow a committed reset. Verify before offering a retry.
      const installation = await farmSetupApi.load().catch(() => null);
      if (installation?.state === 'empty' && installation.revision > revision) {
        client.clear();
        client.setQueryData(setupKey, installation);
        navigate('/setup', { replace: true });
      } else {
        setError(
          cause instanceof Error
            ? cause.message
            : 'Farm data could not be cleared.',
        );
        await client.invalidateQueries({ queryKey: setupKey });
      }
    } finally {
      lock.current = false;
      setPending(false);
    }
  }
  return (
    <>
      <section
        aria-labelledby="clear-farm-heading"
        className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#e6cccc] bg-white p-5"
      >
        <div className="min-w-0">
          <h2
            id="clear-farm-heading"
            className="text-base font-semibold text-[#263f30]"
          >
            Start a new farm
          </h2>
          <p className="mt-1 max-w-xl text-sm text-[#66776d]">
            Clear this farm and its app data to set up a new farm from scratch.
          </p>
        </div>
        <button
          type="button"
          disabled={disabled || pending}
          onClick={() => {
            setConfirmation('');
            setError('');
            dialog.current?.showModal();
          }}
          className="min-h-11 rounded-lg border border-[#a52020] px-4 py-2 text-sm font-semibold text-[#a52020] hover:bg-[#fff5f5] disabled:opacity-45"
        >
          Clear farm data
        </button>
      </section>
      <dialog
        ref={dialog}
        aria-labelledby="clear-farm-title"
        aria-describedby="clear-farm-description"
        onCancel={(event) => {
          if (pending) event.preventDefault();
        }}
        className="fixed inset-0 m-auto max-h-[90dvh] w-[calc(100%-2rem)] max-w-lg overflow-y-auto rounded-2xl border border-[#dfe5df] bg-white p-6 text-[#253247] shadow-xl backdrop:bg-black/40"
      >
        <h2 id="clear-farm-title" className="text-xl font-semibold">
          Are you sure?
        </h2>
        <p
          id="clear-farm-description"
          className="mt-3 text-sm leading-relaxed text-[#66776d]"
        >
          This permanently deletes {farmName}, all its plots and boundaries,
          settings, sensor assignments, schedules, alerts, local irrigation
          history, forecasts and trained models. You will return to farm setup.
          This cannot be undone.
        </p>
        <p className="mt-3 text-sm text-[#66776d]">
          Devices and sensor readings stored in WaziGate will remain.
        </p>
        <form
          className="mt-5 grid gap-3"
          onSubmit={(event) => {
            event.preventDefault();
            void clear();
          }}
        >
          <label
            htmlFor="clear-farm-confirmation"
            className="text-sm font-semibold"
          >
            Type <span className="break-all">{expected}</span> to confirm
          </label>
          <input
            id="clear-farm-confirmation"
            autoComplete="off"
            spellCheck={false}
            value={confirmation}
            disabled={pending}
            onChange={(event) => setConfirmation(event.target.value)}
            className="min-h-11 w-full rounded-lg border border-[#829186] px-3 py-2 text-black"
          />
          {error && (
            <p role="alert" className="text-sm text-red-700">
              {error}
            </p>
          )}
          <div className="mt-3 flex flex-wrap justify-end gap-3">
            <button
              type="button"
              disabled={pending}
              onClick={() => dialog.current?.close()}
              className="min-h-11 rounded-lg border border-[#829186] px-4 py-2 text-sm font-semibold disabled:opacity-45"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={disabled || pending || confirmation !== expected}
              className="min-h-11 rounded-lg bg-[#a52020] px-4 py-2 text-sm font-semibold text-white hover:bg-[#851919] disabled:opacity-45"
            >
              {pending ? 'Clearing…' : 'Clear farm data'}
            </button>
          </div>
        </form>
      </dialog>
    </>
  );
}
