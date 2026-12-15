import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { Check, ImageIcon, Plus, Upload, X } from 'lucide-react';
import { ApiError, explainError, formatDate, type Api, type Gallery, type PersonDetail, type PersonSummary } from './api';
import { Dialog, Message, PeopleList, Photo } from './shared';

type UploadPhoto = {
  id: string; file: File; url: string | null;
  state: 'validating' | 'ready' | 'checking' | 'passed' | 'blocked' | 'failed';
  error?: string; box?: readonly number[];
};

function initialPhoto(file: File): UploadPhoto {
  const id = crypto.randomUUID();
  const error = !['image/jpeg', 'image/png'].includes(file.type) ? 'Choose a JPEG or PNG image.' :
    file.size > 5 * 1024 * 1024 ? 'Choose an image of 5 MiB or less.' : undefined;
  return { id, file, url: error ? null : URL.createObjectURL(file), state: error ? 'blocked' : 'validating', error };
}

async function validateImage(file: File) {
  try {
    const pixels = await createImageBitmap(file);
    const { width, height } = pixels;
    pixels.close();
    if (width * height > 12_000_000 || Math.max(width, height) > 6000) {
      return 'Use an image with at most 12 megapixels and a long edge of 6,000 pixels.';
    }
    return null;
  } catch {
    return 'This image could not be read. Choose another file.';
  }
}

function UploadPreview({ photo }: { photo: UploadPhoto }) {
  const box = photo.box;
  return photo.url ? (
    <div className="upload-preview">
      <img src={photo.url} alt="" draggable={false} />
      {box?.length === 4 && <span className="face-box" aria-hidden="true"
        style={{ left: `${box[0] * 100}%`, top: `${box[1] * 100}%`, width: `${box[2] * 100}%`, height: `${box[3] * 100}%` }} />}
    </div>
  ) : <span className="upload-icon"><ImageIcon size={22} aria-hidden="true" /></span>;
}

export function Enrollment({ api, gallery, revision, initialPerson, close, saved, refresh }: {
  api: Api; gallery: Gallery | null; revision: number; initialPerson: PersonSummary | null; close: () => void;
  saved: (count: number, name: string) => void; refresh: () => void;
}) {
  const [targetMode, setTargetMode] = useState(initialPerson ? 'existing' : 'new');
  const [target, setTarget] = useState(initialPerson);
  const [detail, setDetail] = useState<PersonDetail | null>(null);
  const [name, setName] = useState('');
  const [files, setFiles] = useState<UploadPhoto[]>([]);
  const [consent, setConsent] = useState(false);
  const [samePerson, setSamePerson] = useState(false);
  const [status, setStatus] = useState<'idle' | 'checking' | 'saving'>('idle');
  const [unknown, setUnknown] = useState(false);
  const [error, setError] = useState('');
  const [fileNotice, setFileNotice] = useState('');
  const [detailsFailed, setDetailsFailed] = useState(false);
  const [detailRevision, setDetailRevision] = useState(0);
  const operation = useRef<AbortController | null>(null);
  const urls = useRef(new Set<string>());
  const key = useRef<string | null>(null);
  const mounted = useRef(true);
  const interactionTimer = useRef(0);
  const input = useRef<HTMLInputElement>(null);
  const fileSequenceSize = useRef(0);

  useEffect(() => {
    mounted.current = true;
    const pendingUrls = urls.current;
    return () => {
      mounted.current = false;
      operation.current?.abort();
      window.clearTimeout(interactionTimer.current);
      for (const url of pendingUrls) URL.revokeObjectURL(url);
      pendingUrls.clear();
    };
  }, []);

  useEffect(() => {
    if (targetMode !== 'existing' || !target) return;
    const controller = new AbortController();
    api.person(target.person_id, controller.signal).then(person => {
      if (controller.signal.aborted) return;
      setDetail(person);
      setDetailsFailed(false);
    }).catch(error => {
      if (controller.signal.aborted) return;
      setDetail(null);
      setDetailsFailed(true);
      setError(explainError(error));
    });
    return () => controller.abort();
  }, [api, target, targetMode, revision, detailRevision]);

  function resetConfirmation() {
    setSamePerson(false);
    key.current = null;
    setError('');
  }

  function chooseTarget(person: PersonSummary | null) {
    setTarget(person);
    setDetail(null);
    setDetailsFailed(false);
    resetConfirmation();
  }

  function update(id: string, changes: Partial<UploadPhoto>) {
    setFiles(items => items.map(item => item.id === id ? { ...item, ...changes } : item));
  }

  function selectFiles(selection: FileList | null) {
    if (!selection?.length || !editable) return;
    resetConfirmation();
    const room = Math.max(0, 5 - fileSequenceSize.current);
    setFileNotice(selection.length > room ? 'Select no more than five files per batch.' : '');
    const selected = Array.from(selection).slice(0, room).map(initialPhoto);
    fileSequenceSize.current += selected.length;
    for (const item of selected) {
      if (item.url) urls.current.add(item.url);
      if (item.state === 'validating') {
        void validateImage(item.file).then(validationError => {
          if (!mounted.current) return;
          update(item.id, { state: validationError ? 'blocked' : 'ready', error: validationError ?? undefined });
        });
      }
    }
    setFiles(items => [...items, ...selected]);
  }

  function remove(item: UploadPhoto) {
    if (!editable) return;
    if (item.url) {
      URL.revokeObjectURL(item.url);
      urls.current.delete(item.url);
    }
    fileSequenceSize.current -= 1;
    setFiles(items => items.filter(other => other.id !== item.id));
    setFileNotice('');
    resetConfirmation();
  }

  async function inspect() {
    if (!canCheck || operation.current) return;
    const controller = new AbortController();
    operation.current = controller;
    setStatus('checking');
    resetConfirmation();
    try {
      for (const item of files.filter(item => item.state === 'ready' || item.state === 'failed')) {
        if (controller.signal.aborted) return;
        update(item.id, { state: 'checking', error: undefined, box: undefined });
        try {
          const check = await api.inspect(item.file, controller.signal);
          if (!controller.signal.aborted) update(item.id, { state: 'passed', box: check.box });
        } catch (error) {
          if (!controller.signal.aborted) update(item.id, { state: 'failed', error: explainError(error) });
        }
      }
    } finally {
      if (operation.current === controller) operation.current = null;
      if (!controller.signal.aborted) setStatus('idle');
    }
  }

  async function save() {
    if ((!canSave && !unknown) || operation.current) return;
    const controller = new AbortController();
    operation.current = controller;
    if (!key.current) key.current = crypto.randomUUID();
    setStatus('saving');
    setError('');
    let timedOut = false;
    interactionTimer.current = window.setTimeout(() => { timedOut = true; controller.abort(); }, 20_000);
    try {
      const response = await api.save(targetMode === 'existing' ? target!.person_id : null, normalizedName,
        files.map(item => item.file), key.current, controller.signal);
      if (!controller.signal.aborted) saved(response.added_photo_ids.length, displayName);
    } catch (error) {
      if (!mounted.current || (controller.signal.aborted && !timedOut)) return;
      const uncertain = timedOut || !(error instanceof ApiError) || error.status >= 500;
      setUnknown(uncertain);
      if (uncertain) {
        setError('The save outcome is unknown. Retry this same batch to check whether it was added.');
        return;
      }
      setSamePerson(false);
      key.current = null;
      setError(explainError(error));
      if (error instanceof ApiError) {
        const failed = error.fileIndex === null ? undefined : files[error.fileIndex];
        if (failed) update(failed.id, { state: 'failed', error: explainError(error), box: undefined });
        if (error.status === 409 || error.status === 404) {
          refresh();
          setDetailRevision(value => value + 1);
        }
      }
    } finally {
      window.clearTimeout(interactionTimer.current);
      if (operation.current === controller) operation.current = null;
      if (mounted.current) setStatus('idle');
    }
  }

  const editable = status === 'idle' && !unknown;
  const normalizedName = name.normalize('NFC').trim();
  const validName = normalizedName.length > 0 && Array.from(normalizedName).length <= 80 && !/[\p{Cc}]/u.test(normalizedName);
  const displayName = targetMode === 'existing' ? target?.display_name ?? '' : normalizedName;
  const maxPhotos = gallery?.max_photos_per_person ?? 5;
  const currentDetail = detail?.person_id === target?.person_id ? detail : null;
  const existingCount = targetMode === 'existing' ? currentDetail?.photo_count ?? target?.photo_count ?? 0 : 0;
  const slots = Math.max(0, maxPhotos - existingCount);
  const hasCapacity = files.length <= slots && (targetMode !== 'new' || !gallery || gallery.people_count < gallery.max_people);
  const targetReady = targetMode === 'new' ? validName : Boolean(currentDetail) && !detailsFailed;
  const allPassed = files.length > 0 && files.every(item => item.state === 'passed');
  const hasUnchecked = files.some(item => item.state === 'ready' || item.state === 'failed');
  const canCheck = editable && consent && targetReady && hasCapacity && hasUnchecked && !files.some(item => item.state === 'validating');
  const canSave = editable && consent && samePerson && targetReady && hasCapacity && allPassed;

  return (
    <Dialog title="Add photos" close={close} locked={status === 'saving' || unknown} wide>
      <fieldset disabled={!editable} className="enroll-fields">
        <legend className="sr-only">Profile and photo selection</legend>
        <div className="tab-choice" role="group" aria-label="Enrollment destination">
          <button type="button" aria-pressed={targetMode === 'new'} onClick={() => { setTargetMode('new'); chooseTarget(null); }}>Create a profile</button>
          <button type="button" aria-pressed={targetMode === 'existing'} onClick={() => { setTargetMode('existing'); chooseTarget(null); }}>Add to an existing profile</button>
        </div>
        {targetMode === 'new' ? <label className="field">Display name
          <input type="text" value={name} maxLength={80} onChange={event => { setName(event.target.value); resetConfirmation(); }} placeholder="Enter a display name" />
          {name && !validName && <span className="input-error">Enter a name of 1–80 characters without control characters.</span>}
        </label> : target ? (
          <div className="selected-profile">
            <Photo api={api} personId={target.person_id} photoId={target.cover_photo_id} />
            <div className="person-summary"><strong>{target.display_name}</strong>
              <span className="muted">{target.person_id.slice(0, 8)} · {existingCount} enrolled · {slots} available</span>
            </div>
            <button type="button" className="button secondary small" onClick={() => chooseTarget(null)}>Change profile</button>
          </div>
        ) : <PeopleList api={api} revision={revision} choose={chooseTarget} compact />}

        <div className="drop-zone" onDragOver={(event: DragEvent) => event.preventDefault()} onDrop={(event: DragEvent) => { event.preventDefault(); selectFiles(event.dataTransfer.files); }}>
          <Upload aria-hidden="true" size={25} />
          <div><strong>Choose photos or drag them here</strong><p className="muted">JPEG or PNG · Up to 5 MiB per photo</p></div>
          <button type="button" className="button secondary small" onClick={() => input.current?.click()}>Choose photos</button>
          <input ref={input} className="sr-only" tabIndex={-1} type="file" multiple accept="image/jpeg,image/png" aria-label="Choose photos"
            onChange={(event: ChangeEvent<HTMLInputElement>) => { selectFiles(event.currentTarget.files); event.currentTarget.value = ''; }} />
        </div>
        {!!fileNotice && <Message error>{fileNotice}</Message>}
        {!hasCapacity && <Message error>{slots < files.length
          ? `Only ${slots} ${slots === 1 ? 'photo fits' : 'photos fit'} in this profile. Remove extra files.`
          : 'The gallery has reached its profile limit.'}</Message>}
        {files.length > 0 && <ul className="uploads">
          {files.map(item => <li key={item.id}>
            <UploadPreview photo={item} />
            <div className="person-summary"><strong>{item.file.name}</strong>
              <span className="muted">{(item.file.size / 1024).toFixed(0)} KiB</span>
              <span className={item.error ? 'input-error' : 'file-state'} role="status">
                {item.state === 'passed' ? <><Check size={15} /> Passed</> :
                  item.state === 'validating' || item.state === 'checking' ? 'Checking…' : item.error ?? 'Awaiting check'}
              </span>
            </div>
            <button type="button" className="icon-button" aria-label={`Remove ${item.file.name}`} onClick={() => remove(item)}><X size={18} /></button>
          </li>)}
        </ul>}
        <div className="consent-box">
          <p>The pilot uses enrolled portraits for candidate search, identification, and verification. It stores cropped face images and their templates.
            {targetMode === 'existing' && target ? ` This profile expires on ${formatDate(target.expires_at)}.` : ' New profiles expire 30 days after creation.'}
            {' '}Delete photos or a profile from the photo gallery.</p>
          <label className="checkbox"><input type="checkbox" checked={consent} onChange={event => { setConsent(event.target.checked); resetConfirmation(); }} />
            I have permission to use this participant’s photos for the pilot.</label>
        </div>
        {allPassed && targetReady && <div className="final-confirmation">
          <h3>{displayName} {targetMode === 'existing' && target && <span className="short-id muted">{target.person_id.slice(0, 8)}</span>}</h3>
          <div className="confirmation-previews">
            {targetMode === 'existing' && currentDetail?.photos.map(photo => <Photo key={photo.photo_id} api={api} personId={currentDetail.person_id} photoId={photo.photo_id} />)}
            {files.map(item => item.url && <span className="photo" key={item.id}><img src={item.url} alt="" /></span>)}
          </div>
          <label className="checkbox"><input type="checkbox" checked={samePerson} onChange={event => { setSamePerson(event.target.checked); key.current = null; }} />
            All selected photos show this person.</label>
        </div>}
      </fieldset>
      {error && <Message error>{error}</Message>}
      {detailsFailed && editable && <button className="text-button" onClick={() => setDetailRevision(value => value + 1)}>Reload profile</button>}
      <div className="dialog-actions">
        <button className="button secondary" onClick={close} disabled={status === 'saving' || unknown}>Cancel</button>
        {!unknown && <button className="button secondary" disabled={!canCheck} onClick={inspect}>{status === 'checking' ? 'Checking photos…' : 'Check photos'}</button>}
        <button className="button primary" disabled={unknown ? status === 'saving' : !canSave} onClick={save}>
          <Plus size={18} /> {status === 'saving' ? 'Saving…' : unknown ? 'Retry save' : `Save ${files.length} ${files.length === 1 ? 'photo' : 'photos'}`}
        </button>
      </div>
    </Dialog>
  );
}
