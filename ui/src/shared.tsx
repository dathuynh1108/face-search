import { useEffect, useRef, useState, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, ImageOff, Search, X } from 'lucide-react';
import { ApiError, explainError, formatDate, type Api, type PersonPage, type PersonSummary } from './api';

export function Message({ children, error = false }: { children: ReactNode; error?: boolean }) {
  return <div className={error ? 'message error' : 'message'} role={error ? 'alert' : 'status'}>{children}</div>;
}

export function Dialog({ title, children, close, locked = false, wide = false }: {
  title: string; children: ReactNode; close: () => void; locked?: boolean; wide?: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = dialog.current;
    const opener = document.activeElement;
    node?.showModal();
    return () => {
      node?.close();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus();
    };
  }, []);
  return (
    <dialog ref={dialog} className={wide ? 'dialog wide' : 'dialog'} aria-label={title}
      onCancel={event => { event.preventDefault(); if (!locked) close(); }}>
      <div className="dialog-heading">
        <h2>{title}</h2>
        <button className="icon-button" type="button" aria-label="Close dialog" onClick={close} disabled={locked}><X size={20} /></button>
      </div>
      {children}
    </dialog>
  );
}

export function Photo({ api, personId, photoId, alt = '', className = '', onMissing }: {
  api: Api; personId: string; photoId?: string | null; alt?: string; className?: string; onMissing?: () => void;
}) {
  const [image, setImage] = useState<{ key: string; url: string } | null>(null);
  const callback = useRef(onMissing);
  callback.current = onMissing;
  const key = `${personId}/${photoId ?? ''}`;
  useEffect(() => {
    if (!photoId) return;
    const controller = new AbortController();
    let objectUrl: string | undefined;
    api.photo(personId, photoId, controller.signal).then(blob => {
      if (controller.signal.aborted) return;
      objectUrl = URL.createObjectURL(blob);
      setImage({ key, url: objectUrl });
    }).catch(error => {
      if (!controller.signal.aborted && error instanceof ApiError && [404, 409].includes(error.status)) callback.current?.();
    });
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [api, key, personId, photoId]);
  return <span className={`photo ${className}`}>{image?.key === key
    ? <img src={image.url} alt={alt} draggable={false} />
    : <ImageOff size={20} aria-hidden="true" />}</span>;
}

export function PeopleList({ api, revision, choose, add, onMissing, compact = false }: {
  api: Api; revision: number; choose: (person: PersonSummary) => void; add?: (person: PersonSummary) => void;
  onMissing?: () => void; compact?: boolean;
}) {
  const [query, setQuery] = useState('');
  const [cursors, setCursors] = useState<(string | null)[]>([null]);
  const [page, setPage] = useState<PersonPage | null>(null);
  const [error, setError] = useState('');
  const [reload, setReload] = useState(0);
  const cursor = cursors.at(-1) ?? null;

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      api.people(query.normalize('NFC').trim(), cursor, controller.signal).then(result => {
        if (!controller.signal.aborted) setPage(result);
      }).catch(error => {
        if (!controller.signal.aborted) setError(explainError(error));
      });
    }, query ? 180 : 0);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [api, query, cursor, revision, reload]);

  function navigate(next: (string | null)[]) {
    setPage(null);
    setError('');
    setCursors(next);
  }

  return (
    <div className={compact ? 'people-list compact' : 'people-list'}>
      <label className="search-field"><Search size={18} aria-hidden="true" />
        <input type="search" aria-label="Search by name" placeholder="Search by name" maxLength={80} value={query}
          onChange={event => { navigate([null]); setQuery(event.target.value); }} />
      </label>
      {error && <Message error>{error} <button className="text-button" onClick={() => { navigate([null]); setReload(n => n + 1); }}>Reload profiles</button></Message>}
      {!page && !error && <p className="muted" role="status">Loading profiles…</p>}
      {page?.items.length === 0 && <p className="muted" role="status">{query ? 'No profiles match this name.' : 'No profiles yet.'}</p>}
      <ul className="people-rows">
        {page?.items.map(person => (
          <li key={person.person_id} className="person-row">
            <Photo api={api} personId={person.person_id} photoId={person.cover_photo_id} onMissing={onMissing} />
            <div className="person-summary">
              <strong>{person.display_name}</strong>
              <span className="muted short-id">{person.person_id.slice(0, 8)}</span>
              {!compact && <span className="muted">{person.photo_count} {person.photo_count === 1 ? 'photo' : 'photos'} · Expires {formatDate(person.expires_at)}</span>}
            </div>
            <div className="row-actions">
              {add && <button className="button secondary small" onClick={() => add(person)}>Add photos</button>}
              <button className="button secondary small" aria-label={compact ? `Select ${person.display_name}, ${person.person_id.slice(0, 8)}` : `View profile for ${person.display_name}, ${person.person_id.slice(0, 8)}`}
                onClick={() => choose(person)}>{compact ? 'Select' : 'View profile'}</button>
            </div>
          </li>
        ))}
      </ul>
      {(cursors.length > 1 || page?.next_cursor) && (
        <nav className="pagination" aria-label="Profiles pagination">
          <button className="button secondary small" disabled={cursors.length === 1} onClick={() => navigate(cursors.slice(0, -1))}><ChevronLeft size={16} /> Previous</button>
          <button className="button secondary small" disabled={!page?.next_cursor} onClick={() => { if (page?.next_cursor) navigate([...cursors, page.next_cursor]); }}>Next <ChevronRight size={16} /></button>
        </nav>
      )}
    </div>
  );
}
