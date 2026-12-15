import { useEffect, useRef } from 'react';
import { ApiError, type Api, type Candidate } from './api';
import { Photo } from './shared';

export function CandidateCard({ candidate, api, open, missing }: {
  candidate: Candidate; api: Api; open: () => void; missing: () => void;
}) {
  const onMissing = useRef(missing);
  onMissing.current = missing;
  useEffect(() => {
    const controller = new AbortController();
    let expiry = 0;
    api.person(candidate.person_id, controller.signal).then(person => {
      if (controller.signal.aborted) return;
      const remaining = Date.parse(person.expires_at) - Date.now();
      if (remaining <= 15_000) expiry = window.setTimeout(() => onMissing.current(), Math.max(0, remaining));
    }).catch(error => {
      if (!controller.signal.aborted && error instanceof ApiError && error.status === 404) onMissing.current();
    });
    return () => {
      controller.abort();
      window.clearTimeout(expiry);
    };
  }, [api, candidate.person_id]);

  return (
    <div className="candidate">
      <Photo api={api} personId={candidate.person_id} photoId={candidate.photo_id} onMissing={missing}
        alt={`Enrolled photo for ${candidate.display_name}`} />
      <div className="person-summary"><strong>{candidate.display_name}</strong>
        <span className="muted short-id">{candidate.person_id.slice(0, 8)}</span></div>
      <button className="button secondary small" onClick={open}>View profile</button>
    </div>
  );
}
