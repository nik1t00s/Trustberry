import type React from "react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  ArrowDownToLine,
  ArrowRight,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Database,
  FileCheck2,
  Files,
  FlaskConical,
  LoaderCircle,
  LockKeyhole,
  Moon,
  PanelLeftClose,
  Power,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Sun,
  Tag,
  Upload,
  X,
} from "lucide-react";

type Row = {
  id?: number;
  review_text?: string;
  text?: string;
  rating?: number;
  productValuation?: number;
  product_id?: number;
  nmId?: number;
  color?: string;
  answer?: string;
  seller_answer?: string;
  fake_label?: number;
  predicted_label?: number;
  probability_fake?: number | null;
  predicted_proba?: number;
  _reviewmark_id?: string;
};
type Metrics = {
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1_macro?: number;
  f1?: number;
  roc_auc?: number | null;
  train_size?: number;
  test_size?: number;
  model_label?: string;
  source_file?: string;
  decision_threshold?: number;
  confusion_matrix?: number[][];
  demo?: boolean;
};
type Payload = {
  summary?: Metrics;
  comparison?: { comparison_metrics: (Metrics & { model_label: string })[] };
};
type Session = {
  session_id: string;
  source_name: string;
  total: number;
  labeled_count: number;
};
type SessionView = {
  session: Session;
  record: Row | null;
  progress: {
    total: number;
    labeled: number;
    skipped: number;
    remaining: number;
    percent: number;
  };
};
type TaskResult = {
  rows?: Row[];
  exports?: Record<string, string>;
  warnings?: string[];
  metrics?: Metrics;
  validation?: {
    total_input: number;
    valid_records: number;
    filtered_empty_text: number;
  };
  dataset_summary?: { records_after_validation: number };
};
type Job = {
  id?: string;
  kind?: string;
  status?: "running" | "done" | "error";
  error?: string;
  result?: TaskResult;
};
type State = {
  token: string;
  model_ready: boolean;
  metrics: Payload | null;
  reviews_total: number;
  recent: Row[];
  sessions: Session[];
  job: Job;
  database: string;
  can_exit?: boolean;
  model_options: Record<
    string,
    { label: string; available: boolean; reason: string }
  >;
};
type Tab = "check" | "batch" | "label" | "train";
const sections = [
  { id: "check", label: "Проверка отзыва", icon: ShieldCheck },
  { id: "batch", label: "Пакетный анализ", icon: Files },
  { id: "label", label: "Ручная разметка", icon: Tag },
  { id: "train", label: "Обучение модели", icon: FlaskConical },
] as const;
const pct = (value?: number | null) =>
  value == null ? "—" : `${(value * 100).toFixed(1)}%`;
const initialTab = (): Tab =>
  (({ "/training": "train", "/prediction": "batch", "/labeling": "label" })[
    location.pathname
  ] as Tab) || "check";

function UploadBox({
  file,
  onFile,
  label,
}: {
  file: File | null;
  onFile: (file: File | null) => void;
  label: string;
}) {
  const id = useRef(`file-${Math.random().toString(36).slice(2)}`).current;
  return (
    <label className="upload" htmlFor={id}>
      <span className="upload-icon">
        <Upload size={22} />
      </span>
      <strong>{file?.name || label}</strong>
      <span>
        {file
          ? `${(file.size / 1024).toFixed(1)} КБ · нажмите, чтобы заменить`
          : "CSV, JSON, JSONL, TXT или JSON.ZST · до 32 МБ"}
      </span>
      <input
        id={id}
        type="file"
        accept=".csv,.json,.jsonl,.jl,.txt,.zst"
        onChange={(e) => onFile(e.target.files?.[0] || null)}
      />
    </label>
  );
}
function Empty({
  icon,
  title,
  children,
}: {
  icon: ReactNode;
  title: string;
  children: ReactNode;
}) {
  return (
    <div className="empty">
      <span>{icon}</span>
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}
function Badge({ value }: { value?: number | null }) {
  return value == null ? (
    <span className="badge">Размечен вручную</span>
  ) : (
    <span className={`badge ${value ? "warn" : "safe"}`}>
      {value ? "Требует проверки" : "Без сигнала"}
    </span>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>(initialTab),
    [state, setState] = useState<State | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [job, setJob] = useState<Job>({}),
    [theme, setTheme] = useState(
      () => localStorage.getItem("trustberry-theme") || "light",
    ),
    [closed, setClosed] = useState(false);
  const [text, setText] = useState(""),
    [rating, setRating] = useState(""),
    [product, setProduct] = useState(""),
    [answer, setAnswer] = useState(""),
    [color, setColor] = useState(""),
    [result, setResult] = useState<{
      prediction: number;
      probability_fake: number;
    } | null>(null);
  const [batchFile, setBatchFile] = useState<File | null>(null),
    [trainFile, setTrainFile] = useState<File | null>(null),
    [labelFile, setLabelFile] = useState<File | null>(null),
    [batch, setBatch] = useState<TaskResult | null>(null),
    [training, setTraining] = useState<TaskResult | null>(null),
    [mode, setMode] = useState("single"),
    [model, setModel] = useState("logistic_regression"),
    [speed, setSpeed] = useState("fast"),
    [session, setSession] = useState<SessionView | null>(null),
    [filter, setFilter] = useState("all"),
    [query, setQuery] = useState(""),
    [page, setPage] = useState(0),
    [historyQuery, setHistoryQuery] = useState("");
  const token = useRef(""),
    handled = useRef("");
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("trustberry-theme", theme);
  }, [theme]);
  async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
    const response = await fetch(path, {
      ...init,
      headers: {
        ...(!(init.body instanceof FormData) && init.body
          ? { "Content-Type": "application/json" }
          : {}),
        "X-Trustberry-Token": token.current,
        ...init.headers,
      },
    });
    if (!response.ok) {
      let message = `Ошибка ${response.status}`;
      try {
        const body = await response.json();
        message =
          typeof body.detail === "string"
            ? body.detail
            : "Проверьте заполненные поля и повторите действие.";
      } catch {}
      throw new Error(message);
    }
    return response.json();
  }
  async function refresh() {
    const value = await api<State>("/api/state");
    token.current = value.token;
    setState(value);
    setJob(value.job);
    return value;
  }
  useEffect(() => {
    refresh().catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    if (job.status !== "running") return;
    let active = true;
    const timer = setInterval(() => {
      (document.hidden ? Promise.resolve(job) : api<Job>("/api/job"))
        .then((value) => {
          if (active) setJob(value);
        })
        .catch((e) => {
          if (active) setError(e.message);
        });
    }, 1500);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [job.status]);
  useEffect(() => {
    if (!job.id || job.id === handled.current || job.status === "running")
      return;
    handled.current = job.id;
    if (job.status === "error")
      setError(job.error || "Не удалось завершить задачу.");
    if (job.status === "done") {
      if (job.kind === "batch") setBatch(job.result || null);
      else setTraining(job.result || null);
      refresh().catch((e) => setError(e.message));
    }
  }, [job]);
  async function perform(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function sendFile(
    path: string,
    file: File | null,
    extra: Record<string, string> = {},
  ) {
    if (!file) throw new Error("Сначала выберите файл.");
    if (file.size > 32 * 1024 * 1024) throw new Error("Файл больше 32 МБ.");
    const form = new FormData();
    form.append("dataset", file);
    Object.entries(extra).forEach(([k, v]) => form.append(k, v));
    return api<Job>(path, { method: "POST", body: form });
  }
  const running = job.status === "running",
    disabled = busy || running,
    metrics = state?.metrics?.summary || null;
  const rows = (batch?.rows || [])
    .filter(
      (row) =>
        (filter === "all" || String(row.predicted_label) === filter) &&
        `${row.text} ${row.nmId || ""}`
          .toLowerCase()
          .includes(query.toLowerCase()),
    )
    .sort((a, b) => (b.predicted_proba || 0) - (a.predicted_proba || 0));
  const pages = Math.max(1, Math.ceil(rows.length / 50)),
    currentPage = Math.min(page, pages - 1);
  function navigate(value: Tab) {
    setTab(value);
    history.replaceState(
      null,
      "",
      value === "train"
        ? "/training"
        : value === "batch"
          ? "/prediction"
          : value === "label"
            ? "/labeling"
            : "/",
    );
  }
  if (closed)
    return (
      <div className="closed">
        <img src="/icon.svg" alt="" />
        <h1>До встречи в Trustberry</h1>
        <p>Сервер остановлен. Эту вкладку можно закрыть.</p>
      </div>
    );
  return (
    <div className="shell">
      <aside className="sidebar">
        <a
          className="brand"
          href="/"
          onClick={(e) => {
            e.preventDefault();
            navigate("check");
          }}
        >
          <img src="/icon.svg" alt="" />
          <span>
            Trustberry<small>Мастерская отзывов</small>
          </span>
        </a>
        <div className="nav-caption">РАБОЧЕЕ ПРОСТРАНСТВО</div>
        <nav>
          {sections.map((item) => (
            <button
              key={item.id}
              className={tab === item.id ? "active" : ""}
              aria-current={tab === item.id ? "page" : undefined}
              onClick={() => navigate(item.id)}
            >
              <item.icon size={19} />
              {item.label}
              {tab === item.id && <span className="nav-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="local-card">
            <LockKeyhole size={19} />
            <strong>На вашем компьютере</strong>
            <p>
              Отзывы и модели остаются локально. Облачные сервисы не
              используются.
            </p>
          </div>
          <button
            className="theme-button"
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
          >
            {theme === "light" ? <Moon size={17} /> : <Sun size={17} />}
            <span>
              {theme === "light" ? "Тёмное оформление" : "Светлое оформление"}
            </span>
          </button>
          <span className="version">Trustberry 2.0 · Локальная версия</span>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <span>
            <span className="crumb">Мастерская</span>
            <ChevronRight size={14} />
            {sections.find((x) => x.id === tab)?.label}
          </span>
          <div>
            <span className={`connection ${state ? "online" : ""}`}>
              {state ? "Локальное подключение" : "Подключение…"}
            </span>
            <button
              className="icon-button"
              aria-label="Обновить данные"
              title="Обновить данные"
              disabled={busy}
              onClick={() =>
                perform(async () => {
                  await refresh();
                })
              }
            >
              <RefreshCw size={17} />
            </button>
            {state?.can_exit && (
              <button
                className="icon-button"
                aria-label="Завершить Trustberry"
                title="Завершить Trustberry"
                disabled={disabled}
                onClick={() => {
                  if (
                    window.confirm(
                      "Завершить Trustberry и остановить локальный сервер?",
                    )
                  )
                    perform(async () => {
                      await api("/api/exit", { method: "POST" });
                      setClosed(true);
                    });
                }}
              >
                <Power size={17} />
              </button>
            )}
          </div>
        </header>
        <main>
          <div className="page-heading">
            <div>
              <div className="eyebrow">
                {tab === "check"
                  ? "МЕНЬШЕ ШУМА. БОЛЬШЕ ЯСНОСТИ."
                  : tab === "batch"
                    ? "ВЕСЬ НАБОР ПОД КОНТРОЛЕМ"
                    : tab === "label"
                      ? "ВАШЕ РЕШЕНИЕ ИМЕЕТ ЗНАЧЕНИЕ"
                      : "ОТ РАЗМЕТКИ К МОДЕЛИ"}
              </div>
              <h1>
                {tab === "check"
                  ? "Посмотрим внимательнее."
                  : tab === "batch"
                    ? "Большая картина."
                    : tab === "label"
                      ? "Научим различать."
                      : "Хорошая модель начинается с данных."}
              </h1>
              <p>
                {tab === "check"
                  ? "Проверьте отзыв и решите, стоит ли изучить его подробнее."
                  : tab === "batch"
                    ? "Загрузите отзывы, найдите сигналы и заберите результаты."
                    : tab === "label"
                      ? "Читайте отзывы и сохраняйте свои метки для будущего обучения."
                      : "Обучите классификатор на проверенных примерах и оцените результат."}
              </p>
            </div>
            <span className={`model-pill ${state?.model_ready ? "ready" : ""}`}>
              <span />
              {state?.model_ready ? "Модель готова" : "Модель не обучена"}
            </span>
          </div>
          {error && (
            <div role="alert" className="notice error">
              <CircleHelp size={19} />
              <span>{error}</span>
              <button
                aria-label="Закрыть сообщение"
                onClick={() => setError("")}
              >
                <X size={18} />
              </button>
            </div>
          )}
          {running && (
            <div className="notice progress" role="status">
              <LoaderCircle size={19} className="spin" />
              <span>
                <strong>
                  {job.kind === "batch"
                    ? "Анализируем отзывы"
                    : "Обучаем модель"}
                </strong>{" "}
                · время зависит от размера набора. Дождитесь окончания; вкладку
                можно свернуть.
              </span>
            </div>
          )}
          {!state ? (
            <div className="panel">
              <Empty icon={<Database />} title="Подключаем мастерскую">
                {error ? (
                  <button
                    className="primary"
                    onClick={() =>
                      perform(async () => {
                        await refresh();
                      })
                    }
                  >
                    Повторить подключение
                  </button>
                ) : (
                  "Получаем состояние локального сервера…"
                )}
              </Empty>
            </div>
          ) : (
            <>
              {tab === "check" && (
                <>
                  <div className="check-grid">
                    <section className="panel editor">
                      <div className="panel-heading">
                        <span className="square blue">
                          <FileCheck2 size={21} />
                        </span>
                        <div>
                          <h2>Один отзыв</h2>
                          <p>Текст — главное. Остальное по желанию.</p>
                        </div>
                      </div>
                      <form
                        onSubmit={(e) => {
                          e.preventDefault();
                          perform(async () => {
                            setResult(null);
                            setResult(
                              await api("/predict", {
                                method: "POST",
                                body: JSON.stringify({
                                  review_text: text,
                                  rating: rating ? Number(rating) : null,
                                  product_id: product ? Number(product) : null,
                                  color: color || null,
                                  seller_answer: answer || null,
                                }),
                              }),
                            );
                            await refresh();
                          });
                        }}
                      >
                        <label>
                          Текст отзыва
                          <textarea
                            aria-label="Текст отзыва"
                            required
                            minLength={1}
                            maxLength={20000}
                            value={text}
                            onChange={(e) => {
                              setText(e.target.value);
                              setResult(null);
                            }}
                            placeholder="Вставьте отзыв, который хотите проверить…"
                          />
                        </label>
                        <div className="field-footer">
                          <span>Без ссылок на личность автора</span>
                          <span>
                            {text.length.toLocaleString("ru")} / 20 000
                          </span>
                        </div>
                        <div className="fields">
                          <label>
                            Оценка
                            <select
                              value={rating}
                              onChange={(e) => {
                                setRating(e.target.value);
                                setResult(null);
                              }}
                            >
                              <option value="">Не указана</option>
                              {[1, 2, 3, 4, 5].map((n) => (
                                <option key={n} value={n}>
                                  {n} из 5
                                </option>
                              ))}
                            </select>
                          </label>
                          <label>
                            Артикул
                            <input
                              type="number"
                              min="0"
                              max="9007199254740991"
                              step="1"
                              value={product}
                              onChange={(e) => {
                                setProduct(e.target.value);
                                setResult(null);
                              }}
                              placeholder="Например, 128640"
                            />
                          </label>
                        </div>
                        <details>
                          <summary>Дополнительный контекст</summary>
                          <div className="fields">
                            <label>
                              Цвет
                              <input
                                value={color}
                                maxLength={200}
                                onChange={(e) => {
                                  setColor(e.target.value);
                                  setResult(null);
                                }}
                                placeholder="Не указан"
                              />
                            </label>
                          </div>
                          <label>
                            Ответ продавца
                            <textarea
                              className="short"
                              maxLength={20000}
                              value={answer}
                              onChange={(e) => {
                                setAnswer(e.target.value);
                                setResult(null);
                              }}
                              placeholder="Если есть"
                            />
                          </label>
                        </details>
                        <div className="action-row">
                          <span>
                            <LockKeyhole size={14} /> Локальный анализ
                          </span>
                          <button
                            className="primary"
                            disabled={
                              disabled || !state.model_ready || !text.trim()
                            }
                            type="submit"
                          >
                            {busy ? (
                              <LoaderCircle className="spin" size={17} />
                            ) : (
                              <Sparkles size={17} />
                            )}
                            Проверить отзыв
                            <ArrowRight size={16} />
                          </button>
                        </div>
                        {!state.model_ready && (
                          <p className="helper">
                            Сначала{" "}
                            <button
                              type="button"
                              className="text-button"
                              onClick={() => navigate("train")}
                            >
                              обучите модель
                            </button>{" "}
                            на размеченных отзывах.
                          </p>
                        )}
                      </form>
                    </section>
                    <aside className="result-column">
                      <section
                        className={`panel result-card ${result ? "has-result" : ""}`}
                      >
                        <div className="eyebrow">РЕЗУЛЬТАТ ПРОВЕРКИ</div>
                        {result ? (
                          <>
                            <div
                              className="score-ring"
                              style={
                                {
                                  "--score": `${result.probability_fake * 100}%`,
                                } as React.CSSProperties
                              }
                            >
                              <div>
                                <strong>{pct(result.probability_fake)}</strong>
                                <span>оценка модели</span>
                              </div>
                            </div>
                            <Badge value={result.prediction} />
                            <h2>
                              {result.prediction
                                ? "Стоит присмотреться"
                                : "Явного сигнала нет"}
                            </h2>
                            <p>
                              {result.prediction
                                ? "Модель отнесла отзыв к подозрительному классу. Проверьте содержание и контекст вручную."
                                : "Модель не отнесла отзыв к подозрительному классу. Это не подтверждает подлинность отзыва."}
                            </p>
                          </>
                        ) : (
                          <>
                            <span className="result-symbol">
                              <ShieldCheck size={48} strokeWidth={1.3} />
                            </span>
                            <h2>Сначала — немного контекста</h2>
                            <p>
                              Добавьте отзыв слева. Здесь появятся оценка модели
                              и результат классификации.
                            </p>
                          </>
                        )}
                      </section>
                      <div className="explain">
                        <CircleHelp size={18} />
                        <p>
                          Оценка модели — сигнал, а не доказательство
                          мошенничества. Проценты не калиброваны как вероятность
                          реального события.
                        </p>
                      </div>
                    </aside>
                  </div>
                  <section className="panel history">
                    <div className="section-title">
                      <div>
                        <h2>Недавняя работа</h2>
                        <p>
                          Последние 100 записей · всего в истории{" "}
                          {state.reviews_total.toLocaleString("ru")}
                        </p>
                      </div>
                      <label className="search">
                        <Search size={16} />
                        <input
                          aria-label="Поиск в истории"
                          placeholder="Найти отзыв"
                          value={historyQuery}
                          onChange={(e) => setHistoryQuery(e.target.value)}
                        />
                      </label>
                    </div>
                    {!state.recent.length ? (
                      <Empty
                        icon={<FileCheck2 />}
                        title="Здесь появится история"
                      >
                        Проверьте первый отзыв или загрузите набор для анализа.
                      </Empty>
                    ) : (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>Отзыв</th>
                              <th>Оценка модели</th>
                              <th>Результат</th>
                            </tr>
                          </thead>
                          <tbody>
                            {state.recent
                              .filter((r) =>
                                (r.review_text || "")
                                  .toLowerCase()
                                  .includes(historyQuery.toLowerCase()),
                              )
                              .map((r) => (
                                <tr key={r.id}>
                                  <td>
                                    <span
                                      className="review-cell"
                                      title={r.review_text}
                                    >
                                      {r.review_text}
                                    </span>
                                  </td>
                                  <td>{pct(r.probability_fake)}</td>
                                  <td>
                                    <Badge value={r.predicted_label} />
                                  </td>
                                </tr>
                              ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </section>
                </>
              )}
              {tab === "batch" && (
                <>
                  <section className="panel">
                    <div className="panel-heading">
                      <span className="square blue">
                        <Files size={21} />
                      </span>
                      <div>
                        <h2>Новый набор отзывов</h2>
                        <p>
                          Нужно поле text или review_text. Разметка не
                          требуется.
                        </p>
                      </div>
                    </div>
                    <UploadBox
                      file={batchFile}
                      onFile={setBatchFile}
                      label="Выберите файл с отзывами"
                    />
                    <div className="action-row">
                      <span>Пустые отзывы будут пропущены</span>
                      <button
                        className="primary"
                        disabled={disabled || !state.model_ready || !batchFile}
                        onClick={() =>
                          perform(async () =>
                            setJob(await sendFile("/api/batch", batchFile)),
                          )
                        }
                      >
                        <Sparkles size={17} />
                        Анализировать набор
                      </button>
                    </div>
                    {!state.model_ready && (
                      <p className="helper">
                        Для анализа сначала обучите модель в разделе «Обучение».
                      </p>
                    )}
                  </section>
                  {batch ? (
                    <section className="panel">
                      <div className="section-title">
                        <div>
                          <h2>Результаты анализа</h2>
                          <p>
                            Обработано {batch.rows?.length} · требуют проверки{" "}
                            {
                              batch.rows?.filter((r) => r.predicted_label === 1)
                                .length
                            }{" "}
                            · пропущено пустых{" "}
                            {batch.validation?.filtered_empty_text || 0}
                          </p>
                        </div>
                        <div className="button-group">
                          {Object.entries(batch.exports || {}).map(
                            ([format, url]) => (
                              <a
                                className="secondary"
                                key={format}
                                href={url}
                                download
                              >
                                <ArrowDownToLine size={16} />
                                {format.toUpperCase()}
                              </a>
                            ),
                          )}
                        </div>
                      </div>
                      <div className="filters">
                        <label className="search">
                          <Search size={16} />
                          <input
                            aria-label="Поиск в результатах"
                            placeholder="Текст или артикул"
                            value={query}
                            onChange={(e) => {
                              setQuery(e.target.value);
                              setPage(0);
                            }}
                          />
                        </label>
                        <select
                          aria-label="Фильтр результатов"
                          value={filter}
                          onChange={(e) => {
                            setFilter(e.target.value);
                            setPage(0);
                          }}
                        >
                          <option value="all">Все результаты</option>
                          <option value="1">Требуют проверки</option>
                          <option value="0">Без сигнала</option>
                        </select>
                        <span>По убыванию оценки модели</span>
                      </div>
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>Отзыв</th>
                              <th>Артикул</th>
                              <th>Оценка модели</th>
                              <th>Результат</th>
                            </tr>
                          </thead>
                          <tbody>
                            {rows
                              .slice(currentPage * 50, (currentPage + 1) * 50)
                              .map((row, i) => (
                                <tr key={i}>
                                  <td>
                                    <span
                                      className="review-cell"
                                      title={row.text}
                                    >
                                      {row.text}
                                    </span>
                                  </td>
                                  <td>{row.nmId ?? "—"}</td>
                                  <td>{pct(row.predicted_proba)}</td>
                                  <td>
                                    <Badge value={row.predicted_label} />
                                  </td>
                                </tr>
                              ))}
                          </tbody>
                        </table>
                      </div>
                      {!rows.length && (
                        <p className="helper">
                          По этим условиям ничего не найдено.
                        </p>
                      )}
                      <div className="pagination">
                        <span>Найдено {rows.length} · по 50 на странице</span>
                        <button
                          aria-label="Предыдущая страница"
                          disabled={!currentPage}
                          onClick={() => setPage(currentPage - 1)}
                        >
                          <ChevronLeft size={18} />
                        </button>
                        <span>
                          {currentPage + 1} / {pages}
                        </span>
                        <button
                          aria-label="Следующая страница"
                          disabled={currentPage >= pages - 1}
                          onClick={() => setPage(currentPage + 1)}
                        >
                          <ChevronRight size={18} />
                        </button>
                      </div>
                    </section>
                  ) : (
                    <section className="panel">
                      <Empty
                        icon={<Files />}
                        title="От первого отзыва до целого набора"
                      >
                        После анализа здесь появятся таблица, поиск и выгрузка
                        результатов в CSV и JSONL.
                      </Empty>
                    </section>
                  )}
                </>
              )}
              {tab === "label" && (
                <div className="label-grid">
                  <aside className="panel">
                    <h2>Сессии разметки</h2>
                    <p className="helper">
                      Прогресс сохраняется автоматически.
                    </p>
                    <UploadBox
                      file={labelFile}
                      onFile={setLabelFile}
                      label="Файл для новой сессии"
                    />
                    <button
                      className="primary full"
                      disabled={disabled || !labelFile}
                      onClick={() =>
                        perform(async () => {
                          const form = new FormData();
                          form.append("dataset", labelFile!);
                          setSession(
                            await api("/api/sessions", {
                              method: "POST",
                              body: form,
                            }),
                          );
                          await refresh();
                        })
                      }
                    >
                      Начать разметку
                      <ArrowRight size={16} />
                    </button>
                    <div className="session-list">
                      {state.sessions.map((s) => (
                        <button
                          key={s.session_id}
                          disabled={busy}
                          className={
                            session?.session.session_id === s.session_id
                              ? "selected"
                              : ""
                          }
                          onClick={() =>
                            perform(async () =>
                              setSession(
                                await api(`/api/sessions/${s.session_id}`),
                              ),
                            )
                          }
                        >
                          <Tag size={17} />
                          <span>
                            <strong>{s.source_name}</strong>
                            <small>
                              {s.labeled_count} размечено из {s.total}
                            </small>
                          </span>
                        </button>
                      ))}
                    </div>
                  </aside>
                  <section className="panel labeling">
                    {session ? (
                      <>
                        <div className="section-title">
                          <div>
                            <h2>{session.session.source_name}</h2>
                            <p>
                              {session.progress.labeled} размечено ·{" "}
                              {session.progress.skipped} пропущено · осталось{" "}
                              {session.progress.remaining}
                            </p>
                          </div>
                          {session.progress.labeled > 0 && (
                            <a
                              className="secondary"
                              download
                              href={`/api/sessions/${session.session.session_id}/download`}
                            >
                              <ArrowDownToLine size={16} />
                              JSONL
                            </a>
                          )}
                        </div>
                        <progress value={session.progress.percent} max={100} />
                        {session.record ? (
                          <>
                            <div className="review-paper">
                              <div className="eyebrow">ОТЗЫВ ДЛЯ РАЗМЕТКИ</div>
                              <blockquote>{session.record.text}</blockquote>
                              <div className="metadata">
                                <span>
                                  Артикул {session.record.nmId ?? "—"}
                                </span>
                                <span>
                                  Оценка{" "}
                                  {session.record.productValuation ?? "—"}/5
                                </span>
                                <span>
                                  {session.record.color || "Цвет не указан"}
                                </span>
                              </div>
                              {session.record.answer && (
                                <div className="answer">
                                  <strong>Ответ продавца</strong>
                                  <p>{session.record.answer}</p>
                                </div>
                              )}
                            </div>
                            <p className="helper">
                              Метка — ваше суждение о тексте и контексте. Если
                              данных недостаточно, пропустите отзыв.
                            </p>
                            <div className="decision-buttons">
                              {[
                                {
                                  v: "0",
                                  label: "Без признаков накрутки",
                                  icon: Check,
                                },
                                {
                                  v: "1",
                                  label: "Подозрительный",
                                  icon: Search,
                                },
                                {
                                  v: "skip",
                                  label: "Пропустить",
                                  icon: ArrowRight,
                                },
                              ].map((d) => (
                                <button
                                  key={d.v}
                                  className={
                                    d.v === "0" ? "primary" : "secondary"
                                  }
                                  disabled={busy}
                                  onClick={() =>
                                    perform(async () => {
                                      setSession(
                                        await api(
                                          `/api/sessions/${session.session.session_id}/decision`,
                                          {
                                            method: "POST",
                                            body: JSON.stringify({
                                              record_id:
                                                session.record!._reviewmark_id,
                                              decision: d.v,
                                            }),
                                          },
                                        ),
                                      );
                                      await refresh();
                                    })
                                  }
                                >
                                  <d.icon size={17} />
                                  {d.label}
                                </button>
                              ))}
                            </div>
                          </>
                        ) : (
                          <Empty icon={<Check />} title="Сессия завершена">
                            Скачайте размеченные отзывы и используйте их в
                            разделе «Обучение».
                          </Empty>
                        )}
                      </>
                    ) : (
                      <Empty
                        icon={<Tag />}
                        title="Каждая метка — полезный пример"
                      >
                        Загрузите файл или откройте сохранённую сессию. Отзывы
                        можно помечать или пропускать.
                      </Empty>
                    )}
                  </section>
                </div>
              )}
              {tab === "train" && (
                <>
                  <div className="train-grid">
                    <section className="panel">
                      <div className="panel-heading">
                        <span className="square purple">
                          <FlaskConical size={21} />
                        </span>
                        <div>
                          <h2>Данные и параметры</h2>
                          <p>
                            Нужны тексты и явные метки fake_label / label: 0 или
                            1.
                          </p>
                        </div>
                      </div>
                      <UploadBox
                        file={trainFile}
                        onFile={setTrainFile}
                        label="Выберите размеченный набор"
                      />
                      <div className="fields">
                        <label>
                          Режим
                          <select
                            value={mode}
                            disabled={disabled}
                            onChange={(e) => setMode(e.target.value)}
                          >
                            <option value="single">Одна модель</option>
                            <option
                              value="compare"
                              disabled={
                                Object.values(state.model_options).filter(
                                  (x) => x.available,
                                ).length < 2
                              }
                            >
                              Сравнить доступные модели
                            </option>
                          </select>
                        </label>
                        <label>
                          Модель
                          <select
                            value={model}
                            disabled={disabled || mode === "compare"}
                            onChange={(e) => {
                              setModel(e.target.value);
                              setSpeed("fast");
                            }}
                          >
                            {Object.entries(state.model_options).map(
                              ([key, opt]) => (
                                <option
                                  key={key}
                                  value={key}
                                  disabled={!opt.available}
                                >
                                  {opt.label}
                                  {!opt.available ? " · недоступна" : ""}
                                </option>
                              ),
                            )}
                          </select>
                        </label>
                      </div>
                      <label>
                        Скорость
                        <select
                          value={speed}
                          disabled={disabled}
                          onChange={(e) => setSpeed(e.target.value)}
                        >
                          <option value="fast">Быстрое обучение</option>
                          <option
                            value="tuned"
                            disabled={mode === "single" && model !== "xgboost"}
                          >
                            Подбор параметров XGBoost
                          </option>
                        </select>
                      </label>
                      <p className="helper">
                        Минимум две разные записи каждого класса. Для надёжной
                        оценки потребуется значительно больше примеров.
                        Неразмеченные строки не получают искусственных меток.
                      </p>
                      <div className="action-row">
                        <span>Новая модель станет активной</span>
                        <button
                          className="primary"
                          disabled={disabled || !trainFile}
                          onClick={() =>
                            perform(async () => {
                              if (
                                state.model_ready &&
                                !window.confirm(
                                  "Обучить новую модель и сделать её активной? Исходная модель будет сохранена.",
                                )
                              )
                                return;
                              setJob(
                                await sendFile("/api/training", trainFile, {
                                  mode,
                                  model,
                                  speed,
                                }),
                              );
                            })
                          }
                        >
                          <FlaskConical size={17} />
                          Обучить модель
                        </button>
                      </div>
                    </section>
                    <aside className="panel guide">
                      <div className="eyebrow">ОСМЫСЛЕННОЕ ОБУЧЕНИЕ</div>
                      <h2>
                        Качество начинается
                        <br />с примеров.
                      </h2>
                      <ol>
                        <li>
                          <span>01</span>
                          <div>
                            <strong>Подготовьте отзывы</strong>
                            <p>
                              Соберите разнообразные тексты с понятным
                              происхождением.
                            </p>
                          </div>
                        </li>
                        <li>
                          <span>02</span>
                          <div>
                            <strong>Проверьте разметку</strong>
                            <p>
                              0 — без признаков накрутки, 1 — подозрительный.
                              Уберите противоречия.
                            </p>
                          </div>
                        </li>
                        <li>
                          <span>03</span>
                          <div>
                            <strong>Изучите метрики</strong>
                            <p>
                              Macro-F1 учитывает оба класса. Размер тестовой
                              выборки тоже важен.
                            </p>
                          </div>
                        </li>
                      </ol>
                      <button
                        className="secondary full"
                        disabled={disabled}
                        onClick={() =>
                          perform(async () => {
                            if (
                              window.confirm(
                                "Обучить демонстрационную модель на искусственных примерах? Она станет активной. Для реальной работы затем обучите свою.",
                              )
                            )
                              setJob(
                                await api("/api/demo", { method: "POST" }),
                              );
                          })
                        }
                      >
                        <Sparkles size={16} />
                        Попробовать на демо
                      </button>
                    </aside>
                  </div>
                  {training?.warnings?.map((warning, i) => (
                    <div className="notice caution" key={i}>
                      <CircleHelp size={19} />
                      <span>{warning}</span>
                    </div>
                  ))}
                  {metrics ? (
                    <section className="panel">
                      <div className="section-title">
                        <div>
                          <h2>Активная модель</h2>
                          <p>
                            {metrics.model_label || "Классификатор"} · обучение{" "}
                            {metrics.train_size ?? "—"} · тест{" "}
                            {metrics.test_size ?? "—"}
                          </p>
                        </div>
                        <span className="badge safe">Сохранена локально</span>
                      </div>
                      {metrics.demo && (
                        <div className="notice caution">
                          Демонстрационная модель · искусственные данные.
                          Метрики не показывают качество на реальных отзывах.
                        </div>
                      )}
                      <div className="metric-grid">
                        {[
                          {
                            name: "Macro-F1",
                            value: metrics.f1_macro ?? metrics.f1,
                          },
                          {
                            name: "Точность класса 1",
                            value: metrics.precision,
                          },
                          { name: "Полнота класса 1", value: metrics.recall },
                          { name: "ROC-AUC", value: metrics.roc_auc },
                        ].map((m) => (
                          <div key={m.name}>
                            <span>{m.name}</span>
                            <strong>{pct(m.value)}</strong>
                          </div>
                        ))}
                      </div>
                      <div className="metrics-bottom">
                        <div>
                          <h3>Матрица ошибок</h3>
                          <p>
                            Строки — разметка, столбцы — прогноз. Порядок
                            классов: 0, 1.
                          </p>
                          <div className="matrix">
                            {(
                              metrics.confusion_matrix || [
                                [0, 0],
                                [0, 0],
                              ]
                            )
                              .flat()
                              .map((n, i) => (
                                <span
                                  key={i}
                                  className={
                                    i === 0 || i === 3 ? "correct" : ""
                                  }
                                >
                                  {n}
                                </span>
                              ))}
                          </div>
                        </div>
                        <div>
                          <h3>Как читать результат</h3>
                          <p>
                            Порог классификации:{" "}
                            {pct(metrics.decision_threshold ?? 0.5)}. Accuracy:{" "}
                            {pct(metrics.accuracy)}.
                          </p>
                          <p>
                            Метрики рассчитаны на отложенной части загруженного
                            набора. При сравнении моделей эта же часть
                            используется для выбора победителя; для итоговой
                            проверки нужен отдельный независимый набор.
                          </p>
                          <p>
                            Повторяющиеся тексты исключаются до разделения.
                            Противоречивые метки нужно исправить.
                          </p>
                        </div>
                      </div>
                      {state.metrics?.comparison && (
                        <>
                          <h3>Сравнение моделей</h3>
                          <div className="table-wrap">
                            <table>
                              <thead>
                                <tr>
                                  <th>Модель</th>
                                  <th>Macro-F1</th>
                                  <th>ROC-AUC</th>
                                </tr>
                              </thead>
                              <tbody>
                                {state.metrics.comparison.comparison_metrics.map(
                                  (m) => (
                                    <tr key={m.model_label}>
                                      <td>{m.model_label}</td>
                                      <td>{pct(m.f1)}</td>
                                      <td>{pct(m.roc_auc)}</td>
                                    </tr>
                                  ),
                                )}
                              </tbody>
                            </table>
                          </div>
                        </>
                      )}
                    </section>
                  ) : (
                    <section className="panel">
                      <Empty
                        icon={<FlaskConical />}
                        title="Готовы к первому обучению"
                      >
                        Загрузите проверенную разметку. Здесь появятся метрики и
                        результаты сравнения.
                      </Empty>
                    </section>
                  )}
                </>
              )}
            </>
          )}
          <footer>
            <ShieldCheck size={15} />
            <span>Внимание к данным. Решение за человеком.</span>
            <span>Сделано для спокойной работы</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
