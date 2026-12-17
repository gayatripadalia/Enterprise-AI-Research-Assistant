import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleAlert,
  Clock3,
  CloudUpload,
  Code2,
  Database,
  Eye,
  EyeOff,
  FileSearch,
  FileText,
  Files,
  FolderOpen,
  Gauge,
  KeyRound,
  Layers3,
  Library,
  LoaderCircle,
  LockKeyhole,
  LogOut,
  Mail,
  Menu,
  MessageSquareText,
  Network,
  PanelLeftClose,
  RefreshCw,
  Search,
  Send,
  Settings,
  ShieldCheck,
  Sparkles,
  Tags,
  Trash2,
  UploadCloud,
  UserRound,
  X,
  XCircle,
  Zap,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
  type ReactNode,
} from "react";
import { api, hasStoredSession, setAccessToken } from "./api";
import type {
  AnalyticsResponse,
  AuthResponse,
  ChatMessage,
  ClassificationResponse,
  ComparisonResponse,
  DocumentRecord,
  SearchMode,
  SearchResponse,
  SummaryResponse,
  User,
} from "./types";

type View =
  | "workspace"
  | "assistant"
  | "search"
  | "analysis"
  | "classifier"
  | "account";
type ToastTone = "success" | "error" | "info";
type ToastState = { message: string; tone: ToastTone } | null;

const EMPTY_ANALYTICS: AnalyticsResponse = {
  total_documents: 0,
  processed_documents: 0,
  processing_documents: 0,
  failed_documents: 0,
  total_chunks: 0,
  total_embeddings: 0,
  total_questions: 0,
  answered_questions: 0,
  category_distribution: [],
  top_queried_documents: [],
};

const NAV_ITEMS: Array<{
  id: View;
  label: string;
  description: string;
  icon: typeof Library;
}> = [
  {
    id: "workspace",
    label: "Knowledge base",
    description: "Documents & analytics",
    icon: Library,
  },
  {
    id: "assistant",
    label: "AI Research Assistant",
    description: "Grounded conversations",
    icon: MessageSquareText,
  },
  {
    id: "search",
    label: "Deep search",
    description: "Explore source passages",
    icon: FileSearch,
  },
  {
    id: "analysis",
    label: "Analysis studio",
    description: "Summarize & compare",
    icon: Layers3,
  },
  {
    id: "classifier",
    label: "Domain classifier",
    description: "TensorFlow prediction",
    icon: Tags,
  },
  {
    id: "account",
    label: "Account & security",
    description: "Profile and password",
    icon: Settings,
  },
];

const SUGGESTED_QUESTIONS = [
  "What are the main findings?",
  "Which limitations are reported?",
  "Summarize the methodology.",
  "What evidence supports the conclusion?",
];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function formatDate(value: string): string {
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date(value));
}

function shortName(name: string, limit = 38): string {
  return name.length > limit ? `${name.slice(0, limit - 1)}…` : name;
}

function statusMeta(status: DocumentRecord["status"]) {
  if (status === "PROCESSED") {
    return { label: "Ready", className: "status-ready", icon: CheckCircle2 };
  }
  if (status === "FAILED") {
    return { label: "Failed", className: "status-failed", icon: XCircle };
  }
  return { label: "Processing", className: "status-processing", icon: LoaderCircle };
}

function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string;
  title: string;
  description: string;
  actions?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {actions ? <div className="page-actions">{actions}</div> : null}
    </header>
  );
}

function EmptyState({
  icon: Icon,
  title,
  copy,
  action,
}: {
  icon: typeof FileText;
  title: string;
  copy: string;
  action?: ReactNode;
}) {
  return (
    <div className="empty-state">
      <div className="empty-icon">
        <Icon size={24} />
      </div>
      <h3>{title}</h3>
      <p>{copy}</p>
      {action}
    </div>
  );
}

function DocumentScope({
  documents,
  selected,
  onChange,
  compact = false,
}: {
  documents: DocumentRecord[];
  selected: string[];
  onChange: (selected: string[]) => void;
  compact?: boolean;
}) {
  const ready = documents.filter((document) => document.status === "PROCESSED");
  const toggle = (id: string) => {
    onChange(
      selected.includes(id)
        ? selected.filter((item) => item !== id)
        : [...selected, id],
    );
  };

  return (
    <div className={compact ? "scope-list compact" : "scope-list"}>
      <button
        className={selected.length === 0 ? "scope-item selected" : "scope-item"}
        onClick={() => onChange([])}
        type="button"
      >
        <span className="scope-check">
          {selected.length === 0 ? <Check size={13} /> : null}
        </span>
        <Database size={15} />
        <span>
          <strong>All documents</strong>
          <small>{ready.length} ready sources</small>
        </span>
      </button>
      {ready.map((document) => (
        <button
          className={selected.includes(document.id) ? "scope-item selected" : "scope-item"}
          key={document.id}
          onClick={() => toggle(document.id)}
          type="button"
          title={document.name}
        >
          <span className="scope-check">
            {selected.includes(document.id) ? <Check size={13} /> : null}
          </span>
          <FileText size={15} />
          <span>
            <strong>{shortName(document.name, compact ? 24 : 30)}</strong>
            <small>{document.total_pages} pages</small>
          </span>
        </button>
      ))}
    </div>
  );
}

function MetricCard({
  icon: Icon,
  label,
  value,
  detail,
  tone,
}: {
  icon: typeof Files;
  label: string;
  value: string | number;
  detail: string;
  tone: "blue" | "violet" | "green" | "amber";
}) {
  return (
    <article className="metric-card">
      <div className={`metric-icon ${tone}`}>
        <Icon size={19} />
      </div>
      <div className="metric-label">{label}</div>
      <strong>{value}</strong>
      <span>{detail}</span>
    </article>
  );
}

function UploadZone({
  busy,
  onUpload,
}: {
  busy: boolean;
  onUpload: (files: File[]) => Promise<void>;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const acceptFiles = (files: FileList | null) => {
    if (!files) return;
    const pdfs = Array.from(files).filter(
      (file) => file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf"),
    );
    if (pdfs.length) void onUpload(pdfs);
  };

  const drop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    acceptFiles(event.dataTransfer.files);
  };

  return (
    <div
      className={`upload-zone ${dragging ? "dragging" : ""}`}
      onDragEnter={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDragOver={(event) => event.preventDefault()}
      onDrop={drop}
    >
      <input
        accept=".pdf,application/pdf"
        hidden
        multiple
        onChange={(event) => {
          acceptFiles(event.target.files);
          event.target.value = "";
        }}
        ref={inputRef}
        type="file"
      />
      <div className="upload-illustration">
        {busy ? <LoaderCircle className="spin" size={27} /> : <CloudUpload size={27} />}
      </div>
      <div>
        <h3>{busy ? "Uploading and indexing…" : "Add documents to your workspace"}</h3>
        <p>Drop research PDFs here, or choose files from your computer.</p>
        <span>PDF · up to 25 MB each · multiple files supported</span>
      </div>
      <button
        className="button secondary"
        disabled={busy}
        onClick={() => inputRef.current?.click()}
        type="button"
      >
        <FolderOpen size={16} />
        Browse files
      </button>
    </div>
  );
}

function WorkspaceView({
  documents,
  analytics,
  loading,
  uploading,
  onUpload,
  onRefresh,
  onDelete,
  onReprocess,
  onNavigate,
}: {
  documents: DocumentRecord[];
  analytics: AnalyticsResponse;
  loading: boolean;
  uploading: boolean;
  onUpload: (files: File[]) => Promise<void>;
  onRefresh: () => Promise<void>;
  onDelete: (document: DocumentRecord) => Promise<void>;
  onReprocess: (document: DocumentRecord) => Promise<void>;
  onNavigate: (view: View) => void;
}) {
  const categoryMax = Math.max(
    1,
    ...analytics.category_distribution.map((item) => item.count),
  );

  return (
    <>
      <PageHeader
        actions={
          <>
            <a className="button ghost" href="/docs" target="_blank">
              <Code2 size={16} />
              API docs
            </a>
            <button className="button secondary" onClick={() => void onRefresh()} type="button">
              <RefreshCw className={loading ? "spin" : ""} size={16} />
              Refresh
            </button>
          </>
        }
        description="Ingest, classify, and explore your organization’s research corpus."
        eyebrow="Research workspace"
        title="Knowledge at a glance"
      />

      <section className="metrics-grid">
        <MetricCard
          detail={`${analytics.processing_documents} currently processing`}
          icon={Files}
          label="Documents"
          tone="blue"
          value={analytics.total_documents}
        />
        <MetricCard
          detail="Page-aware searchable passages"
          icon={Layers3}
          label="Indexed chunks"
          tone="violet"
          value={analytics.total_chunks.toLocaleString()}
        />
        <MetricCard
          detail="Semantic vectors available"
          icon={Network}
          label="Embeddings"
          tone="green"
          value={analytics.total_embeddings.toLocaleString()}
        />
        <MetricCard
          detail={`${analytics.answered_questions} grounded answers`}
          icon={MessageSquareText}
          label="Questions"
          tone="amber"
          value={analytics.total_questions}
        />
      </section>

      <UploadZone busy={uploading} onUpload={onUpload} />

      <section className="workspace-grid">
        <article className="panel document-panel">
          <div className="panel-heading">
            <div>
              <h2>Document library</h2>
              <p>{documents.length} sources in this workspace</p>
            </div>
            <button
              className="text-button"
              disabled={!documents.some((document) => document.status === "PROCESSED")}
              onClick={() => onNavigate("assistant")}
              type="button"
            >
              Ask the library <ArrowRight size={14} />
            </button>
          </div>

          {documents.length === 0 && !loading ? (
            <EmptyState
              copy="Upload your first PDF to start building a searchable knowledge base."
              icon={BookOpen}
              title="No documents yet"
            />
          ) : (
            <div className="document-list">
              {documents.map((document) => {
                const status = statusMeta(document.status);
                const StatusIcon = status.icon;
                return (
                  <article className="document-row" key={document.id}>
                    <div className="file-icon">
                      <FileText size={21} />
                      <span>PDF</span>
                    </div>
                    <div className="document-main">
                      <div className="document-title-row">
                        <h3 title={document.name}>{shortName(document.name, 48)}</h3>
                        <span className={`status-badge ${status.className}`}>
                          <StatusIcon
                            className={
                              document.status === "PROCESSING" ||
                              document.status === "PENDING"
                                ? "spin"
                                : ""
                            }
                            size={13}
                          />
                          {status.label}
                        </span>
                      </div>
                      <div className="document-meta">
                        <span>{formatDate(document.uploaded_at)}</span>
                        <i />
                        <span>{formatBytes(document.size_bytes)}</span>
                        {document.total_pages ? (
                          <>
                            <i />
                            <span>{document.total_pages} pages</span>
                            <i />
                            <span>{document.total_chunks} chunks</span>
                          </>
                        ) : null}
                      </div>
                      {document.category ? (
                        <div className="category-line">
                          <Sparkles size={12} />
                          {document.category}
                          {document.category_confidence !== null ? (
                            <span>{Math.round(document.category_confidence * 100)}%</span>
                          ) : null}
                        </div>
                      ) : null}
                      {document.error_message ? (
                        <div className="error-line">{document.error_message}</div>
                      ) : null}
                    </div>
                    <div className="row-actions">
                      <button
                        aria-label={`Reprocess ${document.name}`}
                        onClick={() => void onReprocess(document)}
                        title="Reprocess"
                        type="button"
                      >
                        <RefreshCw size={16} />
                      </button>
                      <button
                        aria-label={`Delete ${document.name}`}
                        className="danger-action"
                        onClick={() => void onDelete(document)}
                        title="Delete"
                        type="button"
                      >
                        <Trash2 size={16} />
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </article>

        <div className="insights-stack">
          <article className="panel">
            <div className="panel-heading">
              <div>
                <h2>Domain coverage</h2>
                <p>TensorFlow classifications</p>
              </div>
              <BarChart3 size={18} />
            </div>
            {analytics.category_distribution.length ? (
              <div className="category-chart">
                {analytics.category_distribution.map((item, index) => (
                  <div className="chart-row" key={item.category}>
                    <div className="chart-label">
                      <span>{item.category}</span>
                      <strong>{item.count}</strong>
                    </div>
                    <div className="chart-track">
                      <div
                        className={`chart-fill chart-color-${(index % 5) + 1}`}
                        style={{ width: `${Math.max(8, (item.count / categoryMax) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState
                copy="Categories will appear after documents are processed."
                icon={Tags}
                title="Awaiting documents"
              />
            )}
          </article>

          <article className="panel">
            <div className="panel-heading">
              <div>
                <h2>Most referenced</h2>
                <p>Sources used in research questions</p>
              </div>
              <Activity size={18} />
            </div>
            {analytics.top_queried_documents.length ? (
              <div className="reference-list">
                {analytics.top_queried_documents.map((document, index) => (
                  <div className="reference-row" key={document.id}>
                    <span className="rank">{String(index + 1).padStart(2, "0")}</span>
                    <FileText size={16} />
                    <span title={document.name}>{shortName(document.name, 28)}</span>
                    <strong>{document.query_count}</strong>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState
                copy="Ask a grounded question to populate usage insights."
                icon={Gauge}
                title="No questions yet"
              />
            )}
          </article>
        </div>
      </section>
    </>
  );
}

function AssistantView({
  documents,
  notify,
}: {
  documents: DocumentRecord[];
  notify: (message: string, tone?: ToastTone) => void;
}) {
  const [selectedDocuments, setSelectedDocuments] = useState<string[]>([]);
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [sending, setSending] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "I’m ready to research your document library. Ask a question and I’ll answer only from retrieved evidence, with page-level citations.",
    },
  ]);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  const submit = async (question = query) => {
    const clean = question.trim();
    if (clean.length < 2 || sending) return;
    if (!documents.some((document) => document.status === "PROCESSED")) {
      notify("Upload and process at least one document first.", "error");
      return;
    }
    setQuery("");
    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: "user", content: clean },
    ]);
    setSending(true);
    try {
      const response = await api.ask(
        clean,
        sessionId,
        selectedDocuments,
        mode,
      );
      setSessionId(response.session_id);
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: response.answer,
          citations: response.citations,
          contexts: response.retrieved_context,
          confidence: response.confidence_score,
        },
      ]);
    } catch (error) {
      notify(error instanceof Error ? error.message : "Question failed.", "error");
    } finally {
      setSending(false);
    }
  };

  const newConversation = () => {
    setSessionId(null);
    setMessages([
      {
        id: crypto.randomUUID(),
        role: "assistant",
        content:
          "New research session started. What would you like to investigate?",
      },
    ]);
  };

  return (
    <div className="assistant-page">
      <PageHeader
        actions={
          <button className="button secondary" onClick={newConversation} type="button">
            <Sparkles size={16} />
            New conversation
          </button>
        }
        description="Ask questions across your library and inspect the evidence behind every answer."
        eyebrow="Citation-grounded RAG"
        title="Enterprise AI Research Assistant"
      />

      <div className="assistant-layout">
        <aside className="chat-sources panel">
          <div className="panel-heading">
            <div>
              <h2>Source scope</h2>
              <p>Choose where to search</p>
            </div>
            <Database size={17} />
          </div>
          <DocumentScope
            documents={documents}
            onChange={setSelectedDocuments}
            selected={selectedDocuments}
          />
          <div className="field">
            <label htmlFor="assistant-mode">Retrieval strategy</label>
            <select
              id="assistant-mode"
              onChange={(event) => setMode(event.target.value as SearchMode)}
              value={mode}
            >
              <option value="hybrid">Hybrid · recommended</option>
              <option value="semantic">Semantic</option>
              <option value="keyword">Keyword</option>
            </select>
          </div>
          <div className="session-card">
            <span>Conversation memory</span>
            <strong>{sessionId ? "Active session" : "Starts with first question"}</strong>
            {sessionId ? <code>{sessionId.slice(0, 12)}…</code> : null}
          </div>
        </aside>

        <section className="chat-panel panel">
          <div className="chat-topbar">
            <div className="assistant-avatar">
              <Bot size={18} />
              <span className="online-dot" />
            </div>
            <div>
              <strong>EARA Assistant</strong>
              <span>Grounded in {selectedDocuments.length || "all"} ready sources</span>
            </div>
            <div className="grounding-badge">
              <CheckCircle2 size={14} />
              Source constrained
            </div>
          </div>

          <div className="messages">
            {messages.map((message) => (
              <div className={`message-row ${message.role}`} key={message.id}>
                {message.role === "assistant" ? (
                  <div className="message-avatar">
                    <Sparkles size={15} />
                  </div>
                ) : null}
                <article className="message-bubble">
                  <div className="message-content">{message.content}</div>
                  {message.citations?.length ? (
                    <div className="citation-list">
                      {message.citations.map((citation) => (
                        <span
                          className="citation-chip"
                          key={`${citation.document_id}-${citation.page_number}`}
                        >
                          <FileText size={12} />
                          {shortName(citation.document_name, 25)} · p. {citation.page_number}
                        </span>
                      ))}
                    </div>
                  ) : null}
                  {typeof message.confidence === "number" ? (
                    <div className="confidence-row">
                      <span>Retrieval confidence</span>
                      <div className="confidence-track">
                        <div style={{ width: `${message.confidence * 100}%` }} />
                      </div>
                      <strong>{Math.round(message.confidence * 100)}%</strong>
                    </div>
                  ) : null}
                  {message.contexts?.length ? (
                    <details className="context-details">
                      <summary>
                        <Library size={14} />
                        Inspect {message.contexts.length} retrieved passages
                        <ChevronDown size={14} />
                      </summary>
                      <div className="context-list">
                        {message.contexts.map((context) => (
                          <article key={context.chunk_id}>
                            <header>
                              <span>
                                {context.document_name} · Page {context.page_number}
                              </span>
                              <strong>{Math.round(context.score * 100)}%</strong>
                            </header>
                            <p>{context.text}</p>
                          </article>
                        ))}
                      </div>
                    </details>
                  ) : null}
                </article>
              </div>
            ))}
            {sending ? (
              <div className="message-row assistant">
                <div className="message-avatar">
                  <Sparkles size={15} />
                </div>
                <div className="message-bubble typing">
                  <i />
                  <i />
                  <i />
                  Searching sources and composing an answer
                </div>
              </div>
            ) : null}
            <div ref={bottomRef} />
          </div>

          {messages.length <= 1 ? (
            <div className="suggestion-row">
              {SUGGESTED_QUESTIONS.map((question) => (
                <button key={question} onClick={() => void submit(question)} type="button">
                  {question}
                </button>
              ))}
            </div>
          ) : null}

          <form
            className="chat-composer"
            onSubmit={(event) => {
              event.preventDefault();
              void submit();
            }}
          >
            <textarea
              aria-label="Research question"
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  void submit();
                }
              }}
              placeholder="Ask a question about your documents…"
              rows={2}
              value={query}
            />
            <button
              aria-label="Send question"
              disabled={query.trim().length < 2 || sending}
              type="submit"
            >
              {sending ? <LoaderCircle className="spin" size={18} /> : <Send size={18} />}
            </button>
            <span>Enter to send · Shift + Enter for a new line</span>
          </form>
        </section>
      </div>
    </div>
  );
}

function SearchView({
  documents,
  notify,
}: {
  documents: DocumentRecord[];
  notify: (message: string, tone?: ToastTone) => void;
}) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [topK, setTopK] = useState(6);
  const [selectedDocuments, setSelectedDocuments] = useState<string[]>([]);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [searching, setSearching] = useState(false);

  const submit = async () => {
    if (query.trim().length < 2) return;
    setSearching(true);
    try {
      setResult(
        await api.search(query.trim(), mode, topK, selectedDocuments),
      );
    } catch (error) {
      notify(error instanceof Error ? error.message : "Search failed.", "error");
    } finally {
      setSearching(false);
    }
  };

  return (
    <>
      <PageHeader
        description="Search exact terms, related concepts, or both—and inspect every ranked passage."
        eyebrow="Retrieval laboratory"
        title="Deep search"
      />

      <section className="search-controls panel">
        <form
          className="search-box"
          onSubmit={(event) => {
            event.preventDefault();
            void submit();
          }}
        >
          <Search size={19} />
          <input
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search methods, findings, limitations, technologies…"
            value={query}
          />
          <button disabled={query.trim().length < 2 || searching} type="submit">
            {searching ? <LoaderCircle className="spin" size={17} /> : "Search"}
          </button>
        </form>
        <div className="search-options">
          <div className="segmented-control">
            {(["hybrid", "semantic", "keyword"] as SearchMode[]).map((item) => (
              <button
                className={mode === item ? "active" : ""}
                key={item}
                onClick={() => setMode(item)}
                type="button"
              >
                {item === "hybrid" ? <Zap size={14} /> : null}
                {item[0].toUpperCase() + item.slice(1)}
              </button>
            ))}
          </div>
          <label>
            Results
            <select onChange={(event) => setTopK(Number(event.target.value))} value={topK}>
              <option value={4}>4</option>
              <option value={6}>6</option>
              <option value={10}>10</option>
              <option value={20}>20</option>
            </select>
          </label>
        </div>
      </section>

      <div className="search-layout">
        <aside className="panel filter-panel">
          <div className="panel-heading">
            <div>
              <h2>Filter sources</h2>
              <p>Optional document scope</p>
            </div>
          </div>
          <DocumentScope
            compact
            documents={documents}
            onChange={setSelectedDocuments}
            selected={selectedDocuments}
          />
          <div className="search-explainer">
            <strong>
              {mode === "hybrid"
                ? "Balanced retrieval"
                : mode === "semantic"
                  ? "Concept matching"
                  : "Exact term matching"}
            </strong>
            <p>
              {mode === "hybrid"
                ? "Combines latent semantic similarity with BM25 keyword relevance."
                : mode === "semantic"
                  ? "Finds passages with conceptually related language."
                  : "Best for identifiers, names, and precise terminology."}
            </p>
          </div>
        </aside>

        <section className="results-panel">
          {result ? (
            <>
              <div className="result-summary">
                <div>
                  <strong>{result.results.length} passages</strong>
                  <span>
                    for “{result.query}” using {result.mode} retrieval
                  </span>
                </div>
              </div>
              {result.results.length ? (
                <div className="result-list">
                  {result.results.map((item, index) => (
                    <article className="search-result panel" key={item.chunk_id}>
                      <div className="result-rank">{String(index + 1).padStart(2, "0")}</div>
                      <div className="result-body">
                        <header>
                          <div>
                            <FileText size={15} />
                            <strong>{item.document_name}</strong>
                            <span>Page {item.page_number}</span>
                          </div>
                          <div className="result-score">
                            <Gauge size={14} />
                            {Math.round(item.score * 100)}%
                          </div>
                        </header>
                        <p>{item.text}</p>
                        <footer>
                          <span>
                            Semantic <strong>{Math.round(item.semantic_score * 100)}%</strong>
                          </span>
                          <span>
                            Keyword <strong>{Math.round(item.keyword_score * 100)}%</strong>
                          </span>
                          <code>{item.chunk_id.split("_").slice(-2).join("_")}</code>
                        </footer>
                      </div>
                    </article>
                  ))}
                </div>
              ) : (
                <div className="panel">
                  <EmptyState
                    copy="Try broader language, another retrieval mode, or include more documents."
                    icon={Search}
                    title="No matching passages"
                  />
                </div>
              )}
            </>
          ) : (
            <div className="panel results-empty">
              <EmptyState
                copy="Search your processed documents to see ranked passages, page references, and retrieval scores."
                icon={FileSearch}
                title="Your evidence will appear here"
              />
            </div>
          )}
        </section>
      </div>
    </>
  );
}

function AnalysisView({
  documents,
  notify,
}: {
  documents: DocumentRecord[];
  notify: (message: string, tone?: ToastTone) => void;
}) {
  const ready = documents.filter((document) => document.status === "PROCESSED");
  const [tab, setTab] = useState<"summary" | "comparison">("summary");
  const [summaryDocument, setSummaryDocument] = useState("");
  const [summary, setSummary] = useState<SummaryResponse | null>(null);
  const [comparisonDocuments, setComparisonDocuments] = useState<string[]>([]);
  const [focus, setFocus] = useState(
    "Compare methodologies, implementation approaches, findings, and limitations",
  );
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [working, setWorking] = useState(false);

  useEffect(() => {
    if (!summaryDocument && ready.length) setSummaryDocument(ready[0].id);
  }, [ready, summaryDocument]);

  const runSummary = async () => {
    if (!summaryDocument) return;
    setWorking(true);
    try {
      setSummary(await api.summarize(summaryDocument));
    } catch (error) {
      notify(error instanceof Error ? error.message : "Summary failed.", "error");
    } finally {
      setWorking(false);
    }
  };

  const runComparison = async () => {
    if (comparisonDocuments.length < 2) {
      notify("Select at least two documents to compare.", "error");
      return;
    }
    setWorking(true);
    try {
      setComparison(await api.compare(comparisonDocuments, focus));
    } catch (error) {
      notify(error instanceof Error ? error.message : "Comparison failed.", "error");
    } finally {
      setWorking(false);
    }
  };

  return (
    <>
      <PageHeader
        description="Turn long documents into structured insight, or compare evidence across sources."
        eyebrow="Synthesis workspace"
        title="Analysis studio"
      />
      <div className="analysis-tabs">
        <button
          className={tab === "summary" ? "active" : ""}
          onClick={() => setTab("summary")}
          type="button"
        >
          <BookOpen size={16} />
          Document summary
        </button>
        <button
          className={tab === "comparison" ? "active" : ""}
          onClick={() => setTab("comparison")}
          type="button"
        >
          <Layers3 size={16} />
          Multi-document comparison
        </button>
      </div>

      {tab === "summary" ? (
        <div className="analysis-layout">
          <aside className="panel analysis-setup">
            <div className="panel-heading">
              <div>
                <h2>Summary brief</h2>
                <p>Select one processed source</p>
              </div>
              <FileText size={18} />
            </div>
            <div className="field">
              <label htmlFor="summary-document">Document</label>
              <select
                id="summary-document"
                onChange={(event) => {
                  setSummaryDocument(event.target.value);
                  setSummary(null);
                }}
                value={summaryDocument}
              >
                {!ready.length ? <option value="">No processed documents</option> : null}
                {ready.map((document) => (
                  <option key={document.id} value={document.id}>
                    {document.name}
                  </option>
                ))}
              </select>
            </div>
            <div className="analysis-deliverables">
              {[
                "Executive overview",
                "Technical synthesis",
                "Evidence bullets",
                "Key takeaways",
              ].map((item) => (
                <span key={item}>
                  <CheckCircle2 size={14} />
                  {item}
                </span>
              ))}
            </div>
            <button
              className="button primary full"
              disabled={!summaryDocument || working}
              onClick={() => void runSummary()}
              type="button"
            >
              {working ? (
                <LoaderCircle className="spin" size={17} />
              ) : (
                <Sparkles size={17} />
              )}
              Generate summary
            </button>
          </aside>

          <section className="analysis-output panel">
            {summary ? (
              <>
                <div className="output-heading">
                  <div>
                    <span className="provider-badge">{summary.provider}</span>
                    <h2>{summary.document_name}</h2>
                  </div>
                  <CheckCircle2 size={20} />
                </div>
                <div className="summary-section executive">
                  <span>01</span>
                  <div>
                    <h3>Executive summary</h3>
                    <p>{summary.executive_summary}</p>
                  </div>
                </div>
                <div className="summary-section">
                  <span>02</span>
                  <div>
                    <h3>Technical summary</h3>
                    <p>{summary.technical_summary}</p>
                  </div>
                </div>
                <div className="summary-columns">
                  <div>
                    <h3>Evidence breakdown</h3>
                    <ul>
                      {summary.bullet_points.map((point, index) => (
                        <li key={`${index}-${point.slice(0, 20)}`}>{point}</li>
                      ))}
                    </ul>
                  </div>
                  <div className="takeaway-card">
                    <h3>
                      <Zap size={16} />
                      Key takeaways
                    </h3>
                    {summary.key_takeaways.map((point, index) => (
                      <p key={`${index}-${point.slice(0, 20)}`}>{point}</p>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <EmptyState
                copy="Choose a source and generate a four-tier, document-grounded brief."
                icon={BookOpen}
                title="Ready to synthesize"
              />
            )}
          </section>
        </div>
      ) : (
        <div className="analysis-layout">
          <aside className="panel analysis-setup">
            <div className="panel-heading">
              <div>
                <h2>Comparison brief</h2>
                <p>Select two or more sources</p>
              </div>
              <Files size={18} />
            </div>
            <DocumentScope
              documents={documents}
              onChange={(selected) => {
                setComparisonDocuments(selected);
                setComparison(null);
              }}
              selected={comparisonDocuments}
            />
            <div className="field">
              <label htmlFor="comparison-focus">Research focus</label>
              <textarea
                id="comparison-focus"
                onChange={(event) => setFocus(event.target.value)}
                rows={4}
                value={focus}
              />
            </div>
            <button
              className="button primary full"
              disabled={comparisonDocuments.length < 2 || working}
              onClick={() => void runComparison()}
              type="button"
            >
              {working ? (
                <LoaderCircle className="spin" size={17} />
              ) : (
                <Network size={17} />
              )}
              Compare {comparisonDocuments.length || ""} documents
            </button>
          </aside>
          <section className="analysis-output panel">
            {comparison ? (
              <>
                <div className="output-heading">
                  <div>
                    <span className="provider-badge">{comparison.provider}</span>
                    <h2>Cross-document analysis</h2>
                    <p>{comparison.focus}</p>
                  </div>
                  <Layers3 size={20} />
                </div>
                <div className="comparison-copy">{comparison.comparison}</div>
                <div className="source-footer">
                  <h3>Evidence sources</h3>
                  <div className="citation-list">
                    {comparison.citations.map((citation) => (
                      <span
                        className="citation-chip"
                        key={`${citation.document_id}-${citation.page_number}`}
                      >
                        <FileText size={12} />
                        {citation.document_name} · p. {citation.page_number}
                      </span>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <EmptyState
                copy="Select at least two documents and define what you want to compare."
                icon={Layers3}
                title="Build a comparison"
              />
            )}
          </section>
        </div>
      )}
    </>
  );
}

function ClassifierView({
  notify,
}: {
  notify: (message: string, tone?: ToastTone) => void;
}) {
  const [text, setText] = useState("");
  const [result, setResult] = useState<ClassificationResponse | null>(null);
  const [working, setWorking] = useState(false);

  const classify = async () => {
    if (text.trim().length < 20) return;
    setWorking(true);
    try {
      setResult(await api.classify(text.trim()));
    } catch (error) {
      notify(error instanceof Error ? error.message : "Classification failed.", "error");
    } finally {
      setWorking(false);
    }
  };

  const examples = [
    {
      label: "Cloud",
      text: "Kubernetes orchestrates containerized microservices across an elastic cloud platform with managed databases and autoscaling.",
    },
    {
      label: "Robotics",
      text: "An autonomous robot combines lidar sensors, localization, motion planning, and actuator control to navigate a warehouse.",
    },
    {
      label: "Cyber security",
      text: "The intrusion detection system identifies malicious network traffic while encryption and authentication protect sensitive records.",
    },
  ];

  return (
    <>
      <PageHeader
        description="Test the persisted TensorFlow model against technical abstracts or document excerpts."
        eyebrow="Machine learning laboratory"
        title="Domain classifier"
      />
      <div className="classifier-layout">
        <section className="panel classifier-input">
          <div className="panel-heading">
            <div>
              <h2>Text sample</h2>
              <p>Paste at least 20 characters</p>
            </div>
            <Sparkles size={18} />
          </div>
          <textarea
            onChange={(event) => {
              setText(event.target.value);
              setResult(null);
            }}
            placeholder="Paste a research abstract, technical description, or document excerpt…"
            rows={13}
            value={text}
          />
          <div className="input-footer">
            <span>{text.length.toLocaleString()} / 50,000 characters</span>
            <button
              className="button primary"
              disabled={text.trim().length < 20 || working}
              onClick={() => void classify()}
              type="button"
            >
              {working ? (
                <LoaderCircle className="spin" size={17} />
              ) : (
                <Tags size={17} />
              )}
              Classify domain
            </button>
          </div>
          <div className="example-prompts">
            <span>Try an example</span>
            {examples.map((example) => (
              <button
                key={example.label}
                onClick={() => {
                  setText(example.text);
                  setResult(null);
                }}
                type="button"
              >
                {example.label}
              </button>
            ))}
          </div>
        </section>

        <section className="panel classifier-result">
          {result ? (
            <div className="prediction">
              <div className="prediction-mark">
                <Network size={27} />
              </div>
              <span>Predicted technical domain</span>
              <h2>{result.category}</h2>
              <div className="prediction-confidence">
                <header>
                  <span>Model confidence</span>
                  <strong>{Math.round(result.confidence * 100)}%</strong>
                </header>
                <div>
                  <i style={{ width: `${result.confidence * 100}%` }} />
                </div>
              </div>
              <dl>
                <div>
                  <dt>Inference provider</dt>
                  <dd>{result.provider}</dd>
                </div>
                <div>
                  <dt>Model artifact</dt>
                  <dd>tf_classifier.keras</dd>
                </div>
                <div>
                  <dt>Supported domains</dt>
                  <dd>7 categories</dd>
                </div>
              </dl>
            </div>
          ) : (
            <EmptyState
              copy="Your prediction, confidence, and inference provider will appear here."
              icon={Tags}
              title="Awaiting a text sample"
            />
          )}
        </section>
      </div>
    </>
  );
}

function AuthScreen({
  onAuthenticated,
}: {
  onAuthenticated: (response: AuthResponse) => void;
}) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [working, setWorking] = useState(false);
  const [guestWorking, setGuestWorking] = useState(false);
  const [error, setError] = useState("");

  const passwordChecks = [
    { label: "8 or more characters", valid: password.length >= 8 },
    { label: "At least one letter", valid: /[A-Za-z]/.test(password) },
    { label: "At least one number", valid: /\d/.test(password) },
  ];

  const changeMode = (nextMode: "login" | "signup") => {
    setMode(nextMode);
    setPassword("");
    setConfirmPassword("");
    setError("");
  };

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError("");
    if (mode === "signup") {
      if (!passwordChecks.every((check) => check.valid)) {
        setError("Create a password that meets every requirement.");
        return;
      }
      if (password !== confirmPassword) {
        setError("The passwords do not match.");
        return;
      }
    }
    setWorking(true);
    try {
      const response =
        mode === "login"
          ? await api.login(email.trim(), password)
          : await api.signup(name.trim(), email.trim(), password);
      onAuthenticated(response);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Authentication could not be completed.",
      );
    } finally {
      setWorking(false);
    }
  };

  const tryAsGuest = async () => {
    setError("");
    setGuestWorking(true);
    try {
      onAuthenticated(await api.guest());
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The guest workspace could not be created.",
      );
    } finally {
      setGuestWorking(false);
    }
  };

  return (
    <div className="auth-page">
      <section className="auth-story">
        <div className="auth-brand">
          <div className="brand-mark">
            <BookOpen size={21} />
          </div>
          <strong>EARA</strong>
        </div>
        <div className="auth-story-copy">
          <div className="eyebrow">Private research intelligence</div>
          <h1>Turn your document library into trusted answers.</h1>
          <p>
            One focused workspace for evidence-grounded conversations, semantic
            discovery, and publication-ready analysis.
          </p>
          <div className="auth-benefits">
            {[
              {
                icon: ShieldCheck,
                title: "Account-isolated research",
                copy: "Your documents, searches, and conversations stay within your account.",
              },
              {
                icon: FileSearch,
                title: "Trace every answer",
                copy: "Inspect the exact source document and page behind each claim.",
              },
              {
                icon: Sparkles,
                title: "Analyze in minutes",
                copy: "Search, summarize, compare, and classify from one workspace.",
              },
            ].map((benefit) => {
              const Icon = benefit.icon;
              return (
                <div className="auth-benefit" key={benefit.title}>
                  <span>
                    <Icon size={18} />
                  </span>
                  <div>
                    <strong>{benefit.title}</strong>
                    <p>{benefit.copy}</p>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
        <div className="auth-story-footer">
          <span>
            <span className="status-dot online" />
            Local-first by default
          </span>
          <a href="/docs" target="_blank">
            API documentation <ArrowRight size={13} />
          </a>
        </div>
      </section>

      <main className="auth-main">
        <div className="auth-card">
          <div className="auth-mobile-brand">
            <div className="brand-mark">
              <BookOpen size={18} />
            </div>
            <strong>EARA</strong>
          </div>
          <div className="auth-card-heading">
            <span>{mode === "login" ? "Welcome back" : "Start researching"}</span>
            <h2>{mode === "login" ? "Sign in to your workspace" : "Create your account"}</h2>
            <p>
              {mode === "login"
                ? "Continue to your private research knowledge base."
                : "Set up a secure workspace in less than a minute."}
            </p>
          </div>

          <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
            <button
              aria-selected={mode === "login"}
              className={mode === "login" ? "active" : ""}
              onClick={() => changeMode("login")}
              role="tab"
              type="button"
            >
              Sign in
            </button>
            <button
              aria-selected={mode === "signup"}
              className={mode === "signup" ? "active" : ""}
              onClick={() => changeMode("signup")}
              role="tab"
              type="button"
            >
              Create account
            </button>
          </div>

          <form className="auth-form" onSubmit={(event) => void submit(event)}>
            {mode === "signup" ? (
              <div className="field">
                <label htmlFor="auth-name">Full name</label>
                <div className="input-with-icon">
                  <UserRound size={17} />
                  <input
                    autoComplete="name"
                    id="auth-name"
                    maxLength={80}
                    onChange={(event) => setName(event.target.value)}
                    placeholder="Avery Morgan"
                    required
                    value={name}
                  />
                </div>
              </div>
            ) : null}
            <div className="field">
              <label htmlFor="auth-email">Email address</label>
              <div className="input-with-icon">
                <Mail size={17} />
                <input
                  autoComplete="email"
                  id="auth-email"
                  maxLength={254}
                  onChange={(event) => setEmail(event.target.value)}
                  placeholder="you@organization.com"
                  required
                  type="email"
                  value={email}
                />
              </div>
            </div>
            <div className="field">
              <label htmlFor="auth-password">Password</label>
              <div className="input-with-icon password-input">
                <LockKeyhole size={17} />
                <input
                  autoComplete={mode === "login" ? "current-password" : "new-password"}
                  id="auth-password"
                  maxLength={128}
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder={mode === "login" ? "Enter your password" : "Create a password"}
                  required
                  type={showPassword ? "text" : "password"}
                  value={password}
                />
                <button
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((visible) => !visible)}
                  type="button"
                >
                  {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
                </button>
              </div>
            </div>

            {mode === "signup" ? (
              <>
                <div className="field">
                  <label htmlFor="auth-confirm-password">Confirm password</label>
                  <div className="input-with-icon">
                    <KeyRound size={17} />
                    <input
                      autoComplete="new-password"
                      id="auth-confirm-password"
                      maxLength={128}
                      onChange={(event) => setConfirmPassword(event.target.value)}
                      placeholder="Repeat your password"
                      required
                      type={showPassword ? "text" : "password"}
                      value={confirmPassword}
                    />
                  </div>
                </div>
                <div className="password-checks">
                  {passwordChecks.map((check) => (
                    <span className={check.valid ? "valid" : ""} key={check.label}>
                      <Check size={12} />
                      {check.label}
                    </span>
                  ))}
                </div>
              </>
            ) : null}

            {error ? (
              <div className="auth-error" role="alert">
                <CircleAlert size={16} />
                <span>{error}</span>
              </div>
            ) : null}

            <button className="button primary auth-submit" disabled={working} type="submit">
              {working ? <LoaderCircle className="spin" size={18} /> : null}
              {mode === "login" ? "Sign in securely" : "Create secure account"}
              {!working ? <ArrowRight size={17} /> : null}
            </button>
          </form>

          <div className="auth-divider">
            <span>or explore first</span>
          </div>
          <button
            className="button secondary guest-submit"
            disabled={guestWorking || working}
            onClick={() => void tryAsGuest()}
            type="button"
          >
            {guestWorking ? (
              <LoaderCircle className="spin" size={17} />
            ) : (
              <Sparkles size={17} />
            )}
            Try without an account
            {!guestWorking ? <ArrowRight size={16} /> : null}
          </button>
          <p className="guest-caption">
            No email required · private 24-hour guest session
          </p>

          <p className="auth-switch">
            {mode === "login" ? "New to EARA?" : "Already have an account?"}
            <button
              onClick={() => changeMode(mode === "login" ? "signup" : "login")}
              type="button"
            >
              {mode === "login" ? "Create an account" : "Sign in"}
            </button>
          </p>
          <p className="auth-policy">
            Sessions are encrypted in transit and automatically expire after seven days.
          </p>
        </div>
      </main>
    </div>
  );
}

function AccountView({
  user,
  onUserUpdated,
  onLogout,
  notify,
}: {
  user: User;
  onUserUpdated: (user: User) => void;
  onLogout: () => Promise<void>;
  notify: (message: string, tone?: ToastTone) => void;
}) {
  const [name, setName] = useState(user.is_guest ? "" : user.name);
  const [email, setEmail] = useState(user.is_guest ? "" : user.email);
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPasswords, setShowPasswords] = useState(false);
  const [savingProfile, setSavingProfile] = useState(false);
  const [savingPassword, setSavingPassword] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);
  const [converting, setConverting] = useState(false);

  useEffect(() => {
    setName(user.is_guest ? "" : user.name);
    setEmail(user.is_guest ? "" : user.email);
  }, [user]);

  const saveProfile = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setSavingProfile(true);
    try {
      const updated = await api.updateProfile(name.trim(), email.trim());
      onUserUpdated(updated);
      notify("Your profile has been updated.", "success");
    } catch (error) {
      notify(error instanceof Error ? error.message : "Profile update failed.", "error");
    } finally {
      setSavingProfile(false);
    }
  };

  const savePassword = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (newPassword !== confirmPassword) {
      notify("The new passwords do not match.", "error");
      return;
    }
    setSavingPassword(true);
    try {
      const response = await api.changePassword(currentPassword, newPassword);
      setAccessToken(response.access_token);
      onUserUpdated(response.user);
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      notify("Password changed and all other sessions signed out.", "success");
    } catch (error) {
      notify(error instanceof Error ? error.message : "Password change failed.", "error");
    } finally {
      setSavingPassword(false);
    }
  };

  const logout = async () => {
    setLoggingOut(true);
    try {
      await onLogout();
    } finally {
      setLoggingOut(false);
    }
  };

  const initials = user.name
    .split(/\s+/)
    .map((part) => part[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  const convertGuest = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (newPassword !== confirmPassword) {
      notify("The passwords do not match.", "error");
      return;
    }
    setConverting(true);
    try {
      const response = await api.convertGuest(name.trim(), email.trim(), newPassword);
      setAccessToken(response.access_token);
      onUserUpdated(response.user);
      setNewPassword("");
      setConfirmPassword("");
      notify("Your guest workspace is now a permanent account.", "success");
    } catch (error) {
      notify(error instanceof Error ? error.message : "Account creation failed.", "error");
    } finally {
      setConverting(false);
    }
  };

  if (user.is_guest) {
    return (
      <>
        <PageHeader
          description="Explore every research tool now, then save this workspace when you are ready."
          eyebrow="No-account trial"
          title="Guest workspace"
          actions={
            <button
              className="button secondary"
              disabled={loggingOut}
              onClick={() => void logout()}
              type="button"
            >
              {loggingOut ? (
                <LoaderCircle className="spin" size={16} />
              ) : (
                <LogOut size={16} />
              )}
              Exit guest mode
            </button>
          }
        />

        <div className="guest-account-layout">
          <section className="guest-upgrade-story">
            <div className="guest-orbit">
              <div className="brand-mark">
                <Sparkles size={21} />
              </div>
            </div>
            <span>Temporary private workspace</span>
            <h2>Your research tools are fully unlocked.</h2>
            <p>
              Upload documents, ask grounded questions, search passages, create
              summaries, compare sources, and test the classifier without providing
              personal information.
            </p>
            <div className="guest-feature-list">
              {[
                "Your documents are isolated from every other user",
                "Guest access remains active for 24 hours",
                "Converting preserves documents and analysis data",
              ].map((item) => (
                <span key={item}>
                  <CheckCircle2 size={15} />
                  {item}
                </span>
              ))}
            </div>
          </section>

          <form
            className="panel guest-conversion-card"
            onSubmit={(event) => void convertGuest(event)}
          >
            <div className="panel-heading">
              <div>
                <h2>Save this workspace</h2>
                <p>Create login details without losing your work</p>
              </div>
              <ShieldCheck size={19} />
            </div>
            <div className="field">
              <label htmlFor="guest-name">Full name</label>
              <input
                autoComplete="name"
                id="guest-name"
                maxLength={80}
                onChange={(event) => setName(event.target.value)}
                placeholder="Avery Morgan"
                required
                value={name}
              />
            </div>
            <div className="field">
              <label htmlFor="guest-email">Email address</label>
              <input
                autoComplete="email"
                id="guest-email"
                maxLength={254}
                onChange={(event) => setEmail(event.target.value)}
                placeholder="you@organization.com"
                required
                type="email"
                value={email}
              />
            </div>
            <div className="field">
              <label htmlFor="guest-password">Create password</label>
              <div className="password-input account-password">
                <input
                  autoComplete="new-password"
                  id="guest-password"
                  maxLength={128}
                  minLength={8}
                  onChange={(event) => setNewPassword(event.target.value)}
                  required
                  type={showPasswords ? "text" : "password"}
                  value={newPassword}
                />
                <button
                  aria-label={showPasswords ? "Hide passwords" : "Show passwords"}
                  onClick={() => setShowPasswords((visible) => !visible)}
                  type="button"
                >
                  {showPasswords ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </div>
            <div className="field">
              <label htmlFor="guest-confirm-password">Confirm password</label>
              <input
                autoComplete="new-password"
                id="guest-confirm-password"
                maxLength={128}
                minLength={8}
                onChange={(event) => setConfirmPassword(event.target.value)}
                required
                type={showPasswords ? "text" : "password"}
                value={confirmPassword}
              />
            </div>
            <button
              className="button primary full"
              disabled={
                converting ||
                name.trim().length < 2 ||
                !email.includes("@") ||
                newPassword.length < 8 ||
                !/[A-Za-z]/.test(newPassword) ||
                !/\d/.test(newPassword) ||
                !confirmPassword
              }
              type="submit"
            >
              {converting ? (
                <LoaderCircle className="spin" size={17} />
              ) : (
                <ShieldCheck size={17} />
              )}
              Create permanent account
            </button>
          </form>
        </div>
      </>
    );
  }

  return (
    <>
      <PageHeader
        description="Manage your identity, password, and active EARA session."
        eyebrow="Workspace administration"
        title="Account & security"
        actions={
          <button
            className="button secondary"
            disabled={loggingOut}
            onClick={() => void logout()}
            type="button"
          >
            {loggingOut ? <LoaderCircle className="spin" size={16} /> : <LogOut size={16} />}
            Sign out
          </button>
        }
      />

      <div className="account-hero panel">
        <div className="account-avatar">{initials}</div>
        <div>
          <span>Authenticated researcher</span>
          <h2>{user.name}</h2>
          <p>{user.email}</p>
        </div>
        <div className="account-verified">
          <ShieldCheck size={17} />
          Verified session
        </div>
      </div>

      <div className="account-grid">
        <form className="panel account-card" onSubmit={(event) => void saveProfile(event)}>
          <div className="panel-heading">
            <div>
              <h2>Profile details</h2>
              <p>Used to personalize your workspace</p>
            </div>
            <UserRound size={18} />
          </div>
          <div className="field">
            <label htmlFor="profile-name">Full name</label>
            <input
              id="profile-name"
              maxLength={80}
              onChange={(event) => setName(event.target.value)}
              required
              value={name}
            />
          </div>
          <div className="field">
            <label htmlFor="profile-email">Email address</label>
            <input
              id="profile-email"
              maxLength={254}
              onChange={(event) => setEmail(event.target.value)}
              required
              type="email"
              value={email}
            />
          </div>
          <button
            className="button primary"
            disabled={
              savingProfile ||
              (name.trim() === user.name && email.trim().toLowerCase() === user.email)
            }
            type="submit"
          >
            {savingProfile ? <LoaderCircle className="spin" size={16} /> : <Check size={16} />}
            Save profile
          </button>
        </form>

        <form className="panel account-card" onSubmit={(event) => void savePassword(event)}>
          <div className="panel-heading">
            <div>
              <h2>Change password</h2>
              <p>Rotates your session credentials</p>
            </div>
            <KeyRound size={18} />
          </div>
          {[
            {
              id: "current-password",
              label: "Current password",
              value: currentPassword,
              setValue: setCurrentPassword,
            },
            {
              id: "new-password",
              label: "New password",
              value: newPassword,
              setValue: setNewPassword,
            },
            {
              id: "confirm-new-password",
              label: "Confirm new password",
              value: confirmPassword,
              setValue: setConfirmPassword,
            },
          ].map((field) => (
            <div className="field" key={field.id}>
              <label htmlFor={field.id}>{field.label}</label>
              <div className="password-input account-password">
                <input
                  autoComplete={field.id === "current-password" ? "current-password" : "new-password"}
                  id={field.id}
                  maxLength={128}
                  minLength={field.id === "current-password" ? 1 : 8}
                  onChange={(event) => field.setValue(event.target.value)}
                  required
                  type={showPasswords ? "text" : "password"}
                  value={field.value}
                />
                <button
                  aria-label={showPasswords ? "Hide passwords" : "Show passwords"}
                  onClick={() => setShowPasswords((visible) => !visible)}
                  type="button"
                >
                  {showPasswords ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </div>
          ))}
          <button
            className="button primary"
            disabled={
              savingPassword ||
              !currentPassword ||
              newPassword.length < 8 ||
              !confirmPassword
            }
            type="submit"
          >
            {savingPassword ? (
              <LoaderCircle className="spin" size={16} />
            ) : (
              <LockKeyhole size={16} />
            )}
            Update password
          </button>
        </form>

        <section className="panel account-card session-card">
          <div className="panel-heading">
            <div>
              <h2>Session details</h2>
              <p>Your current local access</p>
            </div>
            <ShieldCheck size={18} />
          </div>
          <dl>
            <div>
              <dt>Account created</dt>
              <dd>{formatDate(user.created_at)}</dd>
            </div>
            <div>
              <dt>Last sign in</dt>
              <dd>{user.last_login_at ? formatDate(user.last_login_at) : "Current session"}</dd>
            </div>
            <div>
              <dt>Authentication</dt>
              <dd>Secure bearer session</dd>
            </div>
            <div>
              <dt>Session lifetime</dt>
              <dd>7 days</dd>
            </div>
          </dl>
          <div className="security-note">
            <ShieldCheck size={17} />
            <p>
              Passwords are salted and hashed. Raw passwords and session tokens are
              never stored in the database.
            </p>
          </div>
        </section>
      </div>
    </>
  );
}

function Toast({ toast, onClose }: { toast: ToastState; onClose: () => void }) {
  if (!toast) return null;
  const Icon =
    toast.tone === "success"
      ? CheckCircle2
      : toast.tone === "error"
        ? CircleAlert
        : Activity;
  return (
    <div className={`toast ${toast.tone}`}>
      <Icon size={18} />
      <span>{toast.message}</span>
      <button aria-label="Close notification" onClick={onClose} type="button">
        <X size={15} />
      </button>
    </div>
  );
}

export default function App() {
  const [authStatus, setAuthStatus] = useState<
    "checking" | "authenticated" | "anonymous"
  >("checking");
  const [user, setUser] = useState<User | null>(null);
  const [view, setView] = useState<View>("workspace");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsResponse>(EMPTY_ANALYTICS);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [online, setOnline] = useState(false);
  const [toast, setToast] = useState<ToastState>(null);

  const notify = useCallback(
    (message: string, tone: ToastTone = "info") => {
      setToast({ message, tone });
    },
    [],
  );

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 5000);
    return () => window.clearTimeout(timer);
  }, [toast]);

  useEffect(() => {
    let active = true;
    if (!hasStoredSession()) {
      setAuthStatus("anonymous");
      return () => {
        active = false;
      };
    }
    void api
      .me()
      .then((account) => {
        if (!active) return;
        setUser(account);
        setAuthStatus("authenticated");
      })
      .catch(() => {
        if (!active) return;
        setAccessToken(null);
        setAuthStatus("anonymous");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const signedOut = () => {
      setAccessToken(null);
      setUser(null);
      setDocuments([]);
      setAnalytics(EMPTY_ANALYTICS);
      setAuthStatus("anonymous");
      setView("workspace");
    };
    window.addEventListener("eara:unauthorized", signedOut);
    return () => window.removeEventListener("eara:unauthorized", signedOut);
  }, []);

  const refresh = useCallback(async () => {
    try {
      const [documentData, analyticsData, health] = await Promise.all([
        api.documents(),
        api.analytics(),
        api.health(),
      ]);
      setDocuments(documentData);
      setAnalytics(analyticsData);
      setOnline(health.status === "healthy");
    } catch (error) {
      setOnline(false);
      notify(
        error instanceof Error
          ? error.message
          : "The backend service is not reachable.",
        "error",
      );
    } finally {
      setLoading(false);
    }
  }, [notify]);

  useEffect(() => {
    if (authStatus === "authenticated") void refresh();
  }, [authStatus, refresh]);

  const processing = useMemo(
    () =>
      documents.some(
        (document) =>
          document.status === "PENDING" || document.status === "PROCESSING",
      ),
    [documents],
  );

  useEffect(() => {
    if (!processing) return;
    const timer = window.setInterval(() => void refresh(), 2500);
    return () => window.clearInterval(timer);
  }, [processing, refresh]);

  const upload = async (files: File[]) => {
    setUploading(true);
    try {
      const response = await api.upload(files);
      notify(
        `${response.documents.length} document${
          response.documents.length === 1 ? "" : "s"
        } queued for processing.`,
        "success",
      );
      await refresh();
    } catch (error) {
      notify(error instanceof Error ? error.message : "Upload failed.", "error");
    } finally {
      setUploading(false);
    }
  };

  const remove = async (document: DocumentRecord) => {
    if (!window.confirm(`Delete “${document.name}” and its indexed chunks?`)) return;
    try {
      await api.deleteDocument(document.id);
      notify(`${document.name} was deleted.`, "success");
      await refresh();
    } catch (error) {
      notify(error instanceof Error ? error.message : "Delete failed.", "error");
    }
  };

  const reprocess = async (document: DocumentRecord) => {
    try {
      await api.reprocessDocument(document.id);
      notify(`${document.name} was queued for reprocessing.`, "success");
      await refresh();
    } catch (error) {
      notify(error instanceof Error ? error.message : "Reprocessing failed.", "error");
    }
  };

  const navigate = (next: View) => {
    setView(next);
    setSidebarOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const authenticated = (response: AuthResponse) => {
    setAccessToken(response.access_token);
    setUser(response.user);
    setAuthStatus("authenticated");
    setLoading(true);
    setView("workspace");
    notify(`Welcome, ${response.user.name.split(" ")[0]}.`, "success");
  };

  const logout = async () => {
    try {
      await api.logout();
    } catch {
      // Local session state is cleared even if the server is no longer reachable.
    } finally {
      setAccessToken(null);
      setUser(null);
      setDocuments([]);
      setAnalytics(EMPTY_ANALYTICS);
      setAuthStatus("anonymous");
      setView("workspace");
    }
  };

  if (authStatus === "checking") {
    return (
      <div className="app-loading">
        <div className="brand-mark">
          <BookOpen size={21} />
        </div>
        <LoaderCircle className="spin" size={21} />
        <span>Securing your workspace…</span>
      </div>
    );
  }

  if (authStatus === "anonymous" || !user) {
    return <AuthScreen onAuthenticated={authenticated} />;
  }

  const activeItem = NAV_ITEMS.find((item) => item.id === view)!;

  return (
    <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      <aside className={`sidebar ${sidebarOpen ? "mobile-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            <BookOpen size={19} />
          </div>
          <div className="brand-copy">
            <strong>EARA</strong>
            <small>Enterprise AI Research Assistant</small>
          </div>
          <button
            aria-label="Close navigation"
            className="mobile-close"
            onClick={() => setSidebarOpen(false)}
            type="button"
          >
            <X size={18} />
          </button>
        </div>

        <button
          className="workspace-switcher"
          onClick={() => navigate("account")}
          title="Open account settings"
          type="button"
        >
          <div className="workspace-icon">
            {user.name
              .split(/\s+/)
              .map((part) => part[0])
              .join("")
              .slice(0, 2)
              .toUpperCase()}
          </div>
          <span>
            <strong>{user.name}</strong>
            <small>
              {user.is_guest ? "Temporary guest workspace" : user.email}
            </small>
          </span>
          <ChevronDown size={14} />
        </button>

        <nav>
          <div className="nav-label">Workspace</div>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                aria-current={view === item.id ? "page" : undefined}
                className={view === item.id ? "nav-item active" : "nav-item"}
                key={item.id}
                onClick={() => navigate(item.id)}
                title={sidebarCollapsed ? item.label : undefined}
                type="button"
              >
                <Icon size={18} />
                <span>
                  <strong>{item.label}</strong>
                  <small>{item.description}</small>
                </span>
                {item.id === "workspace" && analytics.processing_documents > 0 ? (
                  <i>{analytics.processing_documents}</i>
                ) : null}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className={online ? "status-dot online" : "status-dot"} />
            <span>
              <strong>{online ? "System operational" : "Backend offline"}</strong>
              <small>{online ? "API v1.0 · local" : "Check Uvicorn"}</small>
            </span>
          </div>
          <button
            className="collapse-button"
            onClick={() => setSidebarCollapsed((current) => !current)}
            type="button"
          >
            <PanelLeftClose size={17} />
            <span>Collapse sidebar</span>
          </button>
        </div>
      </aside>

      {sidebarOpen ? (
        <button
          aria-label="Close navigation overlay"
          className="sidebar-overlay"
          onClick={() => setSidebarOpen(false)}
          type="button"
        />
      ) : null}

      <div className="main-column">
        <div className="mobile-header">
          <button
            aria-label="Open navigation"
            onClick={() => setSidebarOpen(true)}
            type="button"
          >
            <Menu size={20} />
          </button>
          <div className="brand-mark">
            <BookOpen size={17} />
          </div>
          <strong>{activeItem.label}</strong>
          <span className={online ? "status-dot online" : "status-dot"} />
        </div>
        <main className="content">
          {user.is_guest && view !== "account" ? (
            <div className="guest-mode-banner">
              <span>
                <Sparkles size={15} />
                <strong>Guest mode</strong>
                Your private trial is active for 24 hours.
              </span>
              <button onClick={() => navigate("account")} type="button">
                Save this workspace <ArrowRight size={14} />
              </button>
            </div>
          ) : null}
          {view === "workspace" ? (
            <WorkspaceView
              analytics={analytics}
              documents={documents}
              loading={loading}
              onDelete={remove}
              onNavigate={navigate}
              onRefresh={refresh}
              onReprocess={reprocess}
              onUpload={upload}
              uploading={uploading}
            />
          ) : null}
          {view === "assistant" ? (
            <AssistantView documents={documents} notify={notify} />
          ) : null}
          {view === "search" ? (
            <SearchView documents={documents} notify={notify} />
          ) : null}
          {view === "analysis" ? (
            <AnalysisView documents={documents} notify={notify} />
          ) : null}
          {view === "classifier" ? <ClassifierView notify={notify} /> : null}
          {view === "account" ? (
            <AccountView
              notify={notify}
              onLogout={logout}
              onUserUpdated={setUser}
              user={user}
            />
          ) : null}
        </main>
      </div>
      <Toast onClose={() => setToast(null)} toast={toast} />
    </div>
  );
}
