import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import ReactMarkdown from 'react-markdown';
import {
  ArrowRight, ArrowUp, BookOpen, ChevronDown, CircleHelp, Database,
  MessageCircle, PanelLeft, Paperclip, Plus, Sparkles, X,
} from 'lucide-react';
import '@fontsource-variable/manrope';
import './styles.css';

const suggestions = {
  'Computer Science': ['What does a CPU do?', 'Explain RAM and ROM', 'What is an algorithm?'],
  'Mechanical Engineering': ['Explain Newton’s second law', 'What is torque?', 'How do gears work?'],
  'Civil Engineering': ['What is a load-bearing wall?', 'How does concrete cure?', 'Explain shear stress'],
  'Electrical Engineering': ['Explain Ohm’s law', 'How does a transformer work?', 'What is a capacitor?'],
};

async function api(path, options) {
  const response = await fetch(`/api${path}`, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'The request could not be completed.');
  return data;
}

const money = (value) => value == null ? '—' : `$${Number(value).toFixed(value === '0' ? 2 : 8)}`;
const count = (value) => value == null ? '—' : Number(value).toLocaleString('en-US');
const time = (value) => value == null ? '—' : `${value.toFixed(2)} s`;

function Brand({ small = false }) {
  return <div className={`brand-icon${small ? ' brand-icon-small' : ''}`}><BookOpen aria-hidden="true" /></div>;
}

function Sidebar({ sessions, active, select, onNew, loading, open, onClose }) {
  return (
    <aside className={`sidebar glass${open ? ' sidebar-open' : ''}`} aria-label="Sessions">
      <div className="brand">
        <Brand />
        <div><div className="brand-name">Study Desk</div><div className="brand-copy">Academic chatbot</div></div>
        <button className="icon-button mobile-only sidebar-close" onClick={onClose} aria-label="Close sessions"><X size={18} /></button>
      </div>
      <button className="new-session" onClick={onNew}><Plus size={19} /> New session</button>
      <div className="sidebar-heading"><span>Sessions</span><span className="session-count">{sessions.length}</span></div>
      <nav className="session-list" aria-label="Saved conversations">
        {loading && <p className="sidebar-muted">Loading sessions…</p>}
        {!loading && sessions.length === 0 && <p className="sidebar-muted">Your sessions will appear here.</p>}
        {sessions.map((session) => (
          <button key={session.id} className={`session-item${active === session.id ? ' selected' : ''}`}
            aria-current={active === session.id ? 'true' : undefined} onClick={() => select(session.id)}>
            <MessageCircle size={16} className="session-icon" aria-hidden="true" />
            <div className="session-text">
              <strong>{session.title || 'New conversation'}</strong>
              <span>{session.branch}</span>
              <span className="session-id" title={session.id}>{session.id}</span>
            </div>
          </button>
        ))}
      </nav>
    </aside>
  );
}

function SessionDialog({ branches, onClose, onCreate, pending, error }) {
  const [branch, setBranch] = useState(branches[0] || '');
  const dialog = useRef(null);
  useEffect(() => { dialog.current.showModal(); }, []);

  return (
    <dialog ref={dialog} className="session-dialog glass" onCancel={(event) => { event.preventDefault(); if (!pending) onClose(); }}>
      <form onSubmit={(event) => { event.preventDefault(); if (branch) onCreate(branch); }}>
        <div className="dialog-head">
          <Brand small />
          <button type="button" className="icon-button" onClick={onClose} disabled={pending} aria-label="Close"><X size={19} /></button>
        </div>
        <h2>New session</h2>
        <label htmlFor="branch">Choose an academic branch</label>
        <div className="select-wrap">
          <select id="branch" value={branch} onChange={(event) => setBranch(event.target.value)} disabled={pending}>
            {branches.map((label) => <option key={label}>{label}</option>)}
          </select>
          <ChevronDown aria-hidden="true" size={18} />
        </div>
        {error && <p className="dialog-error" role="alert">{error}</p>}
        <button className="primary-button" disabled={pending || !branch}>
          {pending ? 'Creating…' : 'Create session'} <ArrowRight size={18} />
        </button>
      </form>
    </dialog>
  );
}

function StartPanel({ session, onNew, onPrompt }) {
  return (
    <div className="start-panel">
      <div className="start-emblem"><BookOpen size={36} strokeWidth={1.65} /></div>
      <h1>{session ? 'What would you like to learn?' : 'Start a study session'}</h1>
      <p>{session ? `Ask a question in ${session.branch} or upload an image to read.` : 'Choose a branch to ask a question or upload an image.'}</p>
      {session ? (
        <div className="suggestions">
          {(suggestions[session.branch] || []).map((text) => (
            <button key={text} className="suggestion glass" onClick={() => onPrompt(text)}>
              {text} <ArrowRight size={15} aria-hidden="true" />
            </button>
          ))}
        </div>
      ) : <button className="primary-button" onClick={onNew}><Plus size={18} /> New session</button>}
    </div>
  );
}

function AnswerMetrics({ turn }) {
  const stats = turn.metrics;
  if (!stats) return <div className="legacy-metrics"><CircleHelp size={15} />Usage and costs are unavailable for this saved turn.</div>;

  const costs = [
    ['Request cost', money(stats.request_cost)], ['Input', money(stats.input_cost)],
    ['Cache write', money(stats.cache_creation_cost)], ['Cache read', money(stats.cache_read_cost)],
    ['Output', money(stats.output_cost)],
    ['Session total', stats.known_session_cost ? `${money(stats.known_session_cost)} known` : money(stats.session_cost)],
  ];
  const usage = [
    ['Input tokens', count(stats.input_tokens)], ['Uncached tokens', count(stats.uncached_input_tokens)],
    ['Cache write tokens', count(stats.cache_creation_tokens)], ['Cache read tokens', count(stats.cache_read_tokens)],
    ['Output tokens', count(stats.output_tokens)], ['Reasoning tokens', count(stats.reasoning_tokens)],
    ['Total tokens', count(stats.total_tokens)], ['Prompt cache', stats.cache_status || '—'],
    ['Cached input', stats.cache_percentage == null ? '—' : `${stats.cache_percentage.toFixed(2)}%`],
    ['Model latency', time(stats.model_latency)],
  ];
  return (
    <div className="answer-metrics">
      <div className="metric-heading">
        <h4>Cost breakdown</h4>
        <span>{time(stats.response_time)} response</span>
      </div>
      <dl className="cost-grid">
        {costs.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
      </dl>
      <details className="usage-details">
        <summary><span>Token usage and source</span><ChevronDown size={16} /></summary>
        {turn.using_llm && (
          <dl className="detail-grid">
            {usage.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
          </dl>
        )}
        <dl className="source-detail">
          {stats.model && <div><dt>Model</dt><dd>{stats.model}</dd></div>}
          <div><dt>Source question</dt><dd>{turn.source_question}</dd></div>
          {turn.combined_score != null && <div><dt>Combined match score</dt><dd>{turn.combined_score.toFixed(3)}</dd></div>}
        </dl>
        <p className="metrics-note">Chat model costs in USD. Embedding charges are separate.</p>
      </details>
    </div>
  );
}

function Turn({ turn }) {
  const Icon = turn.using_llm ? Sparkles : Database;
  return (
    <article className="turn">
      <div className="question-row"><div className="question-bubble">
        {turn.image_name && <div className="turn-attachment"><Paperclip size={14} />{turn.image_name}</div>}
        {turn.question}
      </div></div>
      <div className="answer-row">
        <Brand small />
        <div className="answer-card glass">
          <div className="answer-header">
            <h3>Assistant</h3>
            <strong className={`llm-status ${turn.using_llm ? 'generated' : 'stored'}`}>
              <Icon size={17} aria-hidden="true" />{turn.using_llm ? 'Using LLM' : 'Not Using LLM'}
            </strong>
          </div>
          <div className="answer-text"><ReactMarkdown skipHtml>{turn.answer}</ReactMarkdown></div>
          <AnswerMetrics turn={turn} />
          {turn.warning && <p className="metrics-note">{turn.warning}</p>}
        </div>
      </div>
    </article>
  );
}

function App() {
  const [sessions, setSessions] = useState([]);
  const [branches, setBranches] = useState([]);
  const [active, setActive] = useState(null);
  const [conversations, setConversations] = useState({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [dialog, setDialog] = useState(false);
  const [dialogError, setDialogError] = useState('');
  const [creating, setCreating] = useState(false);
  const [sidebar, setSidebar] = useState(false);
  const [question, setQuestion] = useState('');
  const [image, setImage] = useState(null);
  const [pending, setPending] = useState(null);
  const fileInput = useRef(null);
  const composer = useRef(null);
  const viewport = useRef(null);
  const session = sessions.find((entry) => entry.id === active);
  const turns = active ? conversations[active] : null;

  useEffect(() => {
    api('/sessions').then((data) => {
      setSessions(data.sessions);
      setBranches(data.branches);
      setActive(data.sessions[0]?.id || null);
    }).catch((failure) => setError(failure.message)).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    api(`/sessions/${active}`, { signal: controller.signal })
      .then((data) => setConversations((current) => current[active] ? current : { ...current, [active]: data.turns }))
      .catch((failure) => { if (failure.name !== 'AbortError') setError(failure.message); });
    return () => controller.abort();
  }, [active]);

  useEffect(() => {
    if (viewport.current) viewport.current.scrollTop = viewport.current.scrollHeight;
  }, [turns, pending]);

  function chooseSession(id) {
    setActive(id);
    setSidebar(false);
    setQuestion('');
    setImage(null);
    setError('');
  }

  async function createSession(branch) {
    setCreating(true);
    setDialogError('');
    try {
      const created = await api('/sessions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ branch }),
      });
      setSessions((current) => [created, ...current]);
      setConversations((current) => ({ ...current, [created.id]: [] }));
      chooseSession(created.id);
      setDialog(false);
    } catch (failure) {
      setDialogError(failure.message);
    } finally {
      setCreating(false);
    }
  }

  async function send(event) {
    event.preventDefault();
    if (!active || !turns || pending || (!question.trim() && !image)) return;
    const target = active;
    const form = new FormData();
    const text = question.trim();
    form.append('question', text);
    if (image) form.append('image', image);
    setError('');
    setPending({ id: target, text, image: image?.name });
    try {
      const turn = await api(`/sessions/${target}/messages`, { method: 'POST', body: form });
      setConversations((current) => ({ ...current, [target]: [...(current[target] || []), turn] }));
      setSessions((current) => current.map((item) => item.id === target
        ? { ...item, title: item.title || turn.question, turn_count: item.turn_count + 1 } : item));
      setQuestion('');
      setImage(null);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(null);
    }
  }

  function openDialog() {
    setDialogError('');
    setDialog(true);
  }

  return (
    <div className="app-frame">
      {sidebar && <button className="sidebar-scrim" onClick={() => setSidebar(false)} aria-label="Dismiss session sidebar" />}
      <Sidebar sessions={sessions} active={active} select={chooseSession} onNew={openDialog}
        loading={loading} open={sidebar} onClose={() => setSidebar(false)} />

      <main className="workspace glass">
        <header className="workspace-header">
          <div className="header-title">
            <button className="icon-button mobile-only" onClick={() => setSidebar(true)} aria-label="Open sessions"><PanelLeft size={21} /></button>
            <div>
              <h2>{session?.branch || 'Study Desk'}</h2>
              {session && <span className="header-session">{session.id}</span>}
            </div>
          </div>
          {session && <div className="turn-count"><MessageCircle size={15} aria-hidden="true" />{session.turn_count} {session.turn_count === 1 ? 'turn' : 'turns'}</div>}
        </header>

        <div className="conversation" ref={viewport} aria-label="Conversation" aria-live="polite">
          {loading || (session && !turns) ? <div className="loading">Loading conversation…</div> :
            turns?.length ? <div className="turn-list">{turns.map((turn) => <Turn key={turn.number} turn={turn} />)}</div> : pending?.id === active ? null :
              <StartPanel session={session} onNew={openDialog} onPrompt={(text) => { setQuestion(text); composer.current?.focus(); }} />}
          {pending?.id === active && <div className="pending-turn">
            <div className="question-row"><div className="question-bubble">{pending.text || pending.image}</div></div>
            <div className="pending-answer"><span className="typing"><i /><i /><i /></span> Checking your question…</div>
          </div>}
        </div>

        {error && <div className="error-message" role="alert"><CircleHelp size={18} /><span>{error}</span><button className="icon-button" aria-label="Dismiss message" onClick={() => setError('')}><X size={16} /></button></div>}
        {session && <footer className="composer-area">
          <form className="composer glass" onSubmit={send}>
            {image && <div className="file-chip"><Paperclip size={14} />{image.name}<button type="button" className="icon-button" aria-label="Remove image" onClick={() => setImage(null)}><X size={15} /></button></div>}
            <div className="composer-row">
              <input ref={fileInput} type="file" accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff" hidden
                onChange={(event) => { setImage(event.target.files[0] || null); event.target.value = ''; }} />
              <button type="button" className="icon-button attach" aria-label="Attach an image" title="Attach an image" onClick={() => fileInput.current.click()} disabled={Boolean(pending)}><Paperclip size={21} /></button>
              <textarea ref={composer} value={question} onChange={(event) => setQuestion(event.target.value)}
                placeholder="Ask an academic question…" aria-label="Question" rows={2} disabled={Boolean(pending)}
                onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) send(event); }} />
              <button className="send-button" aria-label="Send question" title="Send question" disabled={Boolean(pending) || !turns || (!question.trim() && !image)}><ArrowUp size={22} /></button>
            </div>
          </form>
          <div className="composer-hint">Enter to send <span>·</span> Shift + Enter for a new line</div>
        </footer>}
      </main>
      {dialog && <SessionDialog branches={branches} onClose={() => setDialog(false)} onCreate={createSession} pending={creating} error={dialogError} />}
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
