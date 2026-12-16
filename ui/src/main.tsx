import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { createRoot } from 'react-dom/client';
import { ArrowRight, ImageIcon, LockKeyhole, LogOut, Plus, ScanFace, Users, Video } from 'lucide-react';
import { ApiError, createApi, explainError, type Gallery, type PersonSummary } from './api';
import { Camera, type CameraHandle } from './camera';
import { Enrollment } from './enrollment';
import { Profile } from './profile';
import { Message, PeopleList } from './shared';
import './styles.css';

const galleryChannel = 'face-search-gallery';

function Brand() {
  return <div className="brand"><ScanFace size={36} strokeWidth={1.65} aria-hidden="true" /><span>Face Search</span></div>;
}

function Login({ onLogin, banner }: { onLogin: (token: string, gallery: Gallery) => void; banner: string }) {
  const [code, setCode] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!code.trim() || pending.current) return;
    const token = code.trim();
    const controller = new AbortController();
    pending.current = controller;
    setLoading(true);
    setError('');
    try {
      const status = await createApi(token, () => {}).gallery(controller.signal, false);
      if (!controller.signal.aborted) onLogin(token, status);
    } catch (error) {
      if (controller.signal.aborted) return;
      setError(error instanceof ApiError && error.status === 401 ? 'The access code is incorrect.' : explainError(error));
    } finally {
      pending.current = null;
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  return (
    <>
      <header className="topbar login-topbar"><Brand /></header>
      <main className="login-wrap">
        <section className="login-card">
          <span className="login-icon"><LockKeyhole size={25} aria-hidden="true" /></span>
          <h1>Operator sign-in</h1>
          <p className="muted">Enter the local access code to open Face Search.</p>
          {banner && <Message>{banner}</Message>}
          {error && <Message error>{error}</Message>}
          <form onSubmit={submit}>
            <label className="field">Access code<input type="password" value={code} onChange={event => setCode(event.target.value)}
              autoComplete="off" spellCheck={false} required disabled={loading} /></label>
            <button className="button primary" disabled={loading || !code.trim()}>{loading ? 'Signing in…' : 'Sign in'} <ArrowRight size={18} aria-hidden="true" /></button>
          </form>
        </section>
      </main>
    </>
  );
}

type Modal =
  | { type: 'enrollment'; target: PersonSummary | null }
  | { type: 'profile'; id: string }
  | null;

function Operator({ token, initialGallery, signOut, expired }: {
  token: string; initialGallery: Gallery; signOut: () => void; expired: () => void;
}) {
  const api = useMemo(() => createApi(token, expired), [token, expired]);
  const [tab, setTab] = useState<'camera' | 'gallery'>('camera');
  const [gallery, setGallery] = useState<Gallery | null>(initialGallery);
  const [revision, setRevision] = useState(0);
  const [modal, setModal] = useState<Modal>(null);
  const [galleryError, setGalleryError] = useState('');
  const [notice, setNotice] = useState('');
  const [verifyTarget, setVerifyTarget] = useState<PersonSummary | null>(null);
  const [cameraKey, setCameraKey] = useState(0);
  const camera = useRef<CameraHandle>(null);
  const refreshRequest = useRef<AbortController | null>(null);
  const channel = useRef<BroadcastChannel | null>(null);

  const refresh = useCallback(() => {
    refreshRequest.current?.abort();
    const request = new AbortController();
    refreshRequest.current = request;
    setRevision(value => value + 1);
    api.gallery(request.signal).then(updated => {
      if (request.signal.aborted) return;
      setGallery(updated);
      setGalleryError('');
    }).catch(error => {
      if (request.signal.aborted) return;
      setGallery(null);
      setGalleryError(explainError(error));
    });
  }, [api]);

  useEffect(() => {
    if (typeof BroadcastChannel !== 'undefined') {
      const updates = new BroadcastChannel(galleryChannel);
      updates.addEventListener('message', refresh);
      channel.current = updates;
    }
    return () => {
      channel.current?.close();
      channel.current = null;
      refreshRequest.current?.abort();
    };
  }, [refresh]);

  function changeTab(next: typeof tab) {
    if (next === tab) return;
    camera.current?.stop();
    setVerifyTarget(null);
    setNotice('');
    setTab(next);
  }

  function openEnrollment(target: PersonSummary | null = null) {
    camera.current?.stop();
    setNotice('');
    setModal({ type: 'enrollment', target });
  }

  function openProfile(id: string) {
    camera.current?.stop();
    setModal({ type: 'profile', id });
  }

  function openVerify(person: PersonSummary) {
    camera.current?.stop();
    setVerifyTarget(person);
    setCameraKey(value => value + 1);
    setTab('camera');
    setModal(null);
  }

  function announceMutation() {
    refresh();
    channel.current?.postMessage('changed');
  }

  const onProfileUnavailable = useCallback((message: string, changed: boolean) => {
    setNotice(message);
    setModal(null);
    refresh();
    if (changed) channel.current?.postMessage('changed');
  }, [refresh]);

  const reopenPicker = useCallback(() => setVerifyTarget(null), []);

  function saved(count: number, name: string) {
    setModal(null);
    setTab('gallery');
    setNotice(`Added ${count} ${count === 1 ? 'photo' : 'photos'} for ${name}.`);
    announceMutation();
  }

  return (
    <>
      <header className="topbar">
        <Brand />
        <nav className="primary-tabs" aria-label="Workspace">
          <button className={tab === 'camera' ? 'active' : ''} aria-current={tab === 'camera' ? 'page' : undefined}
            onClick={() => changeTab('camera')}><Video size={23} aria-hidden="true" /> Camera search</button>
          <button className={tab === 'gallery' ? 'active' : ''} aria-current={tab === 'gallery' ? 'page' : undefined}
            onClick={() => changeTab('gallery')}><ImageIcon size={23} aria-hidden="true" /> Photo gallery</button>
        </nav>
        <div className="header-actions">
          <span className="profile-count"><Users size={20} aria-hidden="true" />{gallery ? `${gallery.people_count} ${gallery.people_count === 1 ? 'profile' : 'profiles'}` : 'Gallery unavailable'}</span>
          <button className="button primary" onClick={() => openEnrollment()}><Plus size={19} aria-hidden="true" /> Add photos</button>
          <button className="button flat sign-out" aria-label="Sign out" onClick={() => { camera.current?.stop(); signOut(); }}><LogOut size={21} aria-hidden="true" /> <span>Sign out</span></button>
        </div>
      </header>
      <main className="workspace">
        {galleryError && <Message error>{galleryError} <button className="text-button" onClick={refresh}>Reload gallery</button></Message>}
        {notice && <div className="success-banner" role="status">{notice}
          <button className="text-button" onClick={() => { changeTab('camera'); setNotice(''); }}>Camera search</button>
          <button className="text-button dismiss" aria-label="Dismiss notification" onClick={() => setNotice('')}>Dismiss</button>
        </div>}
        {gallery?.pipeline_id.startsWith('retina-r50-lvface-b-glint360k-') &&
          <p className="muted">LVFace-B · Vision Transformer{gallery.pipeline_id.endsWith('-flip-v2') ? ' · Flip test' : ''}</p>}
        {tab === 'camera' ? <Camera key={cameraKey} api={api} gallery={gallery} revision={revision} openProfile={openProfile}
          onAdd={() => openEnrollment()} refresh={refresh} handle={camera} initialPerson={verifyTarget} selectVerify={reopenPicker} /> :
          <section className="gallery-section" aria-label="Gallery">
            <h1>Photo gallery</h1>
            {gallery?.people_count === 0 ? <div className="gallery-empty">
              <ImageIcon size={42} strokeWidth={1.4} aria-hidden="true" />
              <h2>The gallery has no photos yet</h2>
              <button className="button primary" onClick={() => openEnrollment()}><Plus size={18} /> Add photos</button>
            </div> : <PeopleList key={revision} api={api} revision={revision} choose={person => openProfile(person.person_id)}
              onMissing={refresh} add={openEnrollment} />}
          </section>}
      </main>
      {modal?.type === 'enrollment' && <Enrollment api={api} gallery={gallery} revision={revision} initialPerson={modal.target}
        close={() => setModal(null)} saved={saved} refresh={refresh} />}
      {modal?.type === 'profile' && <Profile api={api} id={modal.id} revision={revision} close={() => setModal(null)}
        refresh={refresh} changed={announceMutation} add={openEnrollment} verify={openVerify} deleted={onProfileUnavailable} />}
    </>
  );
}

function App() {
  const [session, setSession] = useState<{ token: string; gallery: Gallery } | null>(null);
  const [banner, setBanner] = useState('');
  const expired = useCallback(() => {
    setSession(null);
    setBanner('Your session expired. Sign in again.');
  }, []);

  return session ? <Operator token={session.token} initialGallery={session.gallery} expired={expired}
    signOut={() => { setSession(null); setBanner(''); }} /> : <Login banner={banner}
    onLogin={(token, gallery) => { setBanner(''); setSession({ token, gallery }); }} />;
}

createRoot(document.getElementById('root')!).render(<App />);
