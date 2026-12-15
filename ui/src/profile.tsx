import { useEffect, useRef, useState } from 'react';
import { Plus, Trash2, UserRoundCheck } from 'lucide-react';
import { ApiError, explainError, formatDate, type Api, type PersonDetail, type PersonSummary } from './api';
import { Dialog, Message, Photo } from './shared';

export function Profile({ api, id, revision, close, refresh, changed, add, verify, deleted }: {
  api: Api; id: string; revision: number; close: () => void; refresh: () => void; changed: () => void;
  add: (person: PersonSummary) => void; verify: (person: PersonSummary) => void; deleted: (message: string, changed: boolean) => void;
}) {
  const [profile, setProfile] = useState<PersonDetail | null>(null);
  const [error, setError] = useState('');
  const [confirmation, setConfirmation] = useState<{ photoId: string | null; count: number } | null>(null);
  const [pending, setPending] = useState(false);
  const [localRevision, setLocalRevision] = useState(0);
  const operation = useRef<AbortController | null>(null);

  useEffect(() => () => operation.current?.abort(), []);
  useEffect(() => {
    const controller = new AbortController();
    api.person(id, controller.signal).then(person => {
      if (!controller.signal.aborted) setProfile(person);
    }).catch(error => {
      if (controller.signal.aborted) return;
      if (error instanceof ApiError && error.status === 404) {
        setProfile(null);
        deleted('This profile is no longer available.', false);
      } else setError(explainError(error));
    });
    return () => controller.abort();
  }, [api, id, revision, localRevision, deleted]);

  async function remove() {
    if (!confirmation || !profile || operation.current) return;
    const controller = new AbortController();
    operation.current = controller;
    setPending(true);
    setError('');
    try {
      try {
        await api.delete(id, confirmation.photoId, controller.signal);
      } catch (error) {
        if (!(error instanceof ApiError && error.status === 404)) throw error;
      }
      if (controller.signal.aborted) return;
      if (confirmation.photoId) {
        setProfile(null);
        setConfirmation(null);
        changed();
        setLocalRevision(value => value + 1);
      } else {
        deleted(`Deleted ${profile.display_name} and their enrolled photos.`, true);
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        setError(explainError(error));
        if (error instanceof ApiError && error.status === 409) {
          setConfirmation(null);
          setLocalRevision(value => value + 1);
          refresh();
        }
      }
    } finally {
      if (operation.current === controller) operation.current = null;
      if (!controller.signal.aborted) setPending(false);
    }
  }

  const title = confirmation ? 'Confirm deletion' : 'Profile details';

  return (
    <Dialog title={title} close={confirmation ? () => { setConfirmation(null); setError(''); } : close} locked={pending} wide>
      {!profile && !error && <p className="muted" role="status">Loading profile…</p>}
      {error && <Message error>{error}</Message>}
      {profile && (confirmation ? (
        <>
          <p>Delete {confirmation.count} {confirmation.count === 1 ? 'photo' : 'photos'} for <strong>{profile.display_name}</strong>{confirmation.photoId ? '?' : ' and remove the profile?'}</p>
          <p className="muted">This removes the enrolled {confirmation.count === 1 ? 'photo' : 'photos'} and matching templates.</p>
          <div className="dialog-actions">
            <button className="button secondary" disabled={pending} onClick={() => { setConfirmation(null); setError(''); }}>Cancel</button>
            <button className="button danger" disabled={pending} onClick={remove}><Trash2 size={18} />
              {pending ? 'Deleting…' : confirmation.photoId ? 'Delete photo' : 'Delete profile'}
            </button>
          </div>
        </>
      ) : (
        <>
          <div className="profile-summary">
            <Photo api={api} personId={id} photoId={profile.cover_photo_id} onMissing={() => { setLocalRevision(value => value + 1); refresh(); }} />
            <div><h3>{profile.display_name}</h3><div className="muted profile-id">{profile.person_id}</div>
              <p className="muted">{profile.photo_count} {profile.photo_count === 1 ? 'photo' : 'photos'} · Expires {formatDate(profile.expires_at)}</p></div>
          </div>
          <div className="profile-actions">
            <button className="button primary" disabled={profile.photo_count >= 5} onClick={() => add(profile)}><Plus size={18} /> Add photos</button>
            <button className="button secondary" onClick={() => verify(profile)}><UserRoundCheck size={18} /> Verify 1:1</button>
          </div>
          <ul className="profile-photos">
            {profile.photos.map((photo, index) => <li key={photo.photo_id}>
              <Photo api={api} personId={id} photoId={photo.photo_id} alt={`Enrolled photo ${index + 1}`}
                onMissing={() => { setLocalRevision(value => value + 1); refresh(); }} />
              <span className="muted">{formatDate(photo.created_at)}</span>
              {profile.photo_count > 1 && <button className="text-button danger-text" aria-label={`Delete photo ${index + 1}`}
                onClick={() => { setError(''); setConfirmation({ photoId: photo.photo_id, count: 1 }); }}>Delete photo</button>}
            </li>)}
          </ul>
          {profile.photo_count >= 5 && <p className="muted">This profile has no enrollment slots left.</p>}
          <div className="dialog-actions">
            <button className="button secondary danger-text" onClick={() => { setError(''); setConfirmation({ photoId: null, count: profile.photo_count }); }}>
              <Trash2 size={17} /> Delete profile
            </button>
          </div>
        </>
      ))}
    </Dialog>
  );
}
