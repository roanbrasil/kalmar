// Notebook commands share one registry across the menu bar, palette and shortcut help.
const narrow = matchMedia("(max-width: 850px)");
function reflowEditors() {
  requestAnimationFrame(() =>
    document.querySelectorAll("article textarea:not([hidden])").forEach(resize),
  );
}
function panel(show) {
  document.body.classList.toggle("folded", !show);
  $("sidebar").inert = !show;
  if (!narrow.matches)
    sessionStorage.setItem("kalmar-sidebar", show ? "on" : "off");
  reflowEditors();
}
function showPanel(id) {
  panel(true);
  document
    .querySelectorAll(".sidepane")
    .forEach((n) => (n.hidden = n.id !== id));
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.tab === id));
  if (id === "files") refreshFiles();
  if (id === "library") $("labQuery").focus();
}
function updateTitle() {
  document.title = (doc.title || "Sem título") + " · Kalmar";
  $("tutorial").classList.toggle(
    "active",
    doc.title === "Transformer · encoder e decoder",
  );
}
function recordLab(title) {
  const tutorialName = "Transformer · encoder e decoder";
  let known = [tutorialName, ...Object.keys(examples)];
  let recents = JSON.parse(sessionStorage.getItem("kalmar-examples") || "[]");
  if (known.includes(title)) recents = [title, ...recents];
  recents = [
    ...new Set([
      ...recents,
      tutorialName,
      "Energia solar",
      "Depurar tensores",
      "Qwen nos Spark",
    ]),
  ]
    .filter((t) => known.includes(t))
    .slice(0, 5);
  sessionStorage.setItem("kalmar-examples", JSON.stringify(recents));
  $("recent").replaceChildren();
  for (const t of recents) {
    const b = el("button", t);
    b.classList.toggle("active", t === title);
    b.onclick = () => (t === tutorialName ? tutorial() : lab(t));
    $("recent").append(b);
  }
  if (narrow.matches) panel(false);
}
async function refreshFiles() {
  const list = $("fileList");
  list.textContent = "Lendo arquivos…";
  try {
    const files = await api("files");
    list.replaceChildren();
    if (!files.length) list.textContent = "Nenhum arquivo enviado.";
    for (const { name, size } of files) {
      const row = el("div"),
        title = el("strong", name);
      row.append(title, el("span", size.toLocaleString("pt-BR") + " bytes"));
      function action(label, fn) {
        let b = el("button", label);
        b.onclick = fn;
        row.append(b);
      }
      action("Usar", () => {
        if (busy) return;
        insert(
          "rust",
          "table(" +
            JSON.stringify((gpuMode ? "/tmp/" : "/uploads/") + name) +
            ")?;",
        );
        if (narrow.matches) panel(false);
      });
      action("Baixar", async () => {
        const r = await fetch("/api/readfile", {
          method: "POST",
          headers: { "x-kalmar-key": key },
          body: name,
        });
        if (!r.ok) throw Error(await r.text());
        const link = el("a");
        link.download = name;
        link.href = URL.createObjectURL(await r.blob());
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      });
      action("Excluir", async () => {
        if (!confirm("Excluir o arquivo " + name + " deste kernel?")) return;
        await api("deletefile", name);
        refreshFiles();
      });
      list.append(row);
    }
  } catch (e) {
    list.textContent = String(e);
  }
}
function moveSelected(delta) {
  if (!doc.cells[selected + delta]) return;
  edit(() => {
    const [x] = doc.cells.splice(selected, 1);
    doc.cells.splice((selected += delta), 0, x);
  });
  selectCell(selected);
}
function currentCell() {
  return doc.cells[selected];
}
function currentArticle() {
  return $("book").children[selected];
}
function textArea() {
  return currentArticle()?.querySelector("textarea");
}
function clearCell(c) {
  delete c.out;
  delete c.num;
  delete c.time;
  delete c.ok;
}
function setKind(kind) {
  if (!currentCell() || currentCell().kind === kind) return;
  edit(() => {
    currentCell().kind = kind;
    clearCell(currentCell());
  });
  focusAt(selected);
}
function insertAbove(kind) {
  edit(() => doc.cells.splice(selected, 0, { kind, source: "" }));
  focusAt(selected);
}
function pasteCell(above) {
  if (!clip) return notice("Copie uma célula primeiro.");
  edit(() => {
    selected = Math.min(doc.cells.length, selected + (above ? 0 : 1));
    doc.cells.splice(selected, 0, structuredClone(clip));
  });
  selectCell(selected);
}
function toggleComments() {
  if (currentCell()?.kind !== "rust" || busy) return;
  const t = textArea(),
    start = t.value.lastIndexOf("\n", t.selectionStart - 1) + 1;
  let end = t.value.indexOf(
    "\n",
    Math.max(t.selectionStart, t.selectionEnd - 1),
  );
  if (end < 0) end = t.value.length;
  const lines = t.value.slice(start, end).split("\n"),
    remove = lines.every((l) => /^\s*\/\//.test(l));
  const result = lines
    .map((l) =>
      remove ? l.replace(/^(\s*)\/\/ ?/, "$1") : l.replace(/^(\s*)/, "$1// "),
    )
    .join("\n");
  remember();
  t.setRangeText(result, start, end, "select");
  t.dispatchEvent(new Event("input"));
  t.focus();
}
async function runNext() {
  if (!currentCell()) return;
  const i = selected;
  if (await run(i)) {
    if (doc.cells[i + 1]) selectCell(i + 1);
    else insert("rust");
  }
}
function goToCell() {
  const i = Number(
    prompt(
      "Número da célula (1 a " + doc.cells.length + ")",
      String(selected + 1),
    ),
  );
  if (Number.isInteger(i) && i >= 1 && i <= doc.cells.length) selectCell(i - 1);
}
function showOutput(hide) {
  for (const a of $("book").children)
    if (!a.classList.contains("md")) a.querySelector("output").hidden = hide;
}
function theme() {
  const dark = document.body.classList.toggle("night");
  localStorage.setItem("kalmar-theme", dark ? "night" : "day");
}
function toggleSource() {
  const hidden = document.body.classList.toggle("resultsOnly");
  if (!hidden) reflowEditors();
}
function variables() {
  panel(true);
  $("inspector").open = true;
  $("sidebar").scrollTop = 0;
  refreshVariables();
}
function commands() {
  const copy = () => {
    if (currentCell()) clip = structuredClone(currentCell());
  };
  const remove = () => edit(() => doc.cells.splice(selected, 1));
  const files = $("openfile"),
    uploads = $("upload");
  const alertRestart = () =>
    confirm("Reiniciar o kernel e remover variáveis e uploads?");
  return {
    Arquivo: [
      ["Novo notebook", () => lab("Novo notebook")],
      ["Abrir notebook…", () => files.click()],
      ["Abrir exemplo…", () => showPanel("library")],
      [
        "Renomear",
        () => {
          $("titlebox").focus();
          $("titlebox").select();
        },
      ],
      ["Salvar", save, "Ctrl S"],
      [
        "Marcar versão",
        async () => {
          await checkpoint(true);
          $("tools").showModal();
        },
      ],
      ["Histórico de versões", openTools],
      null,
      ["Enviar CSV ou Parquet…", () => uploads.click()],
      ["Baixar notebook (.ipynb)", () => downloadBook(false)],
      ["Baixar sem saídas", () => downloadBook(false, true)],
      ["Baixar código Rust (.rs)", () => downloadBook(true)],
      ["Imprimir ou salvar PDF", () => print()],
      ["Compartilhar sessão", share],
    ],
    Editar: [
      ["Desfazer alteração de células", () => undo(), "Z"],
      ["Refazer alteração de células", () => undo(true), "Shift Z"],
      null,
      [
        "Recortar célula",
        () => {
          copy();
          remove();
        },
        "X",
      ],
      ["Copiar célula", copy, "C"],
      ["Colar acima", () => pasteCell(true)],
      ["Colar abaixo", () => pasteCell(false), "V"],
      [
        "Duplicar célula",
        () => {
          copy();
          pasteCell(false);
        },
      ],
      ["Excluir célula", remove, "D D"],
      null,
      [
        "Localizar e substituir",
        () => {
          openTools();
          $("query").focus();
        },
        "Ctrl F",
      ],
      ["Comentar ou descomentar", toggleComments, "Ctrl /"],
    ],
    Exibir: [
      [
        "Mostrar ou ocultar painel",
        () => panel(document.body.classList.contains("folded")),
      ],
      ["Sumário", () => showPanel("summary")],
      ["Variáveis e tensores", variables],
      ["Arquivos do kernel", () => showPanel("files")],
      ["Mostrar ou ocultar código", toggleSource],
      ["Alternar números de linha", toggleNumbers],
      ["Expandir todas as saídas", () => showOutput(false)],
      ["Recolher todas as saídas", () => showOutput(true)],
      ["Tema claro ou escuro", theme],
      [
        "Tela cheia",
        () =>
          document.fullscreenElement
            ? document.exitFullscreen()
            : document.documentElement.requestFullscreen(),
      ],
    ],
    Inserir: [
      ["Rust acima", () => insertAbove("rust"), "A"],
      ["Rust abaixo", () => insert("rust"), "B"],
      ["Markdown acima", () => insertAbove("md")],
      ["Markdown abaixo", () => insert("md")],
      ["Título de seção", () => insert("md", "## Nova seção")],
      [
        "Tabela Markdown",
        () => insert("md", "| Coluna | Valor |\n| --- | ---: |\n| A | 1 |"),
      ],
      ["Código de leitura de dados…", () => uploads.click()],
    ],
    Célula: [
      ["Editar célula", () => focusAt(selected), "Enter"],
      ["Converter em Rust", () => setKind("rust"), "Y"],
      ["Converter em Markdown", () => setKind("md"), "M"],
      ["Mover para cima", () => moveSelected(-1), "Alt ↑"],
      ["Mover para baixo", () => moveSelected(1), "Alt ↓"],
      [
        "Dividir no cursor",
        () => {
          if (textArea()) split(selected, textArea());
        },
        "Ctrl Shift −",
      ],
      ["Unir com a próxima", mergeNext],
      ["Ir para célula…", goToCell],
      ["Primeira célula", () => selectCell(0)],
      ["Última célula", () => selectCell(doc.cells.length - 1)],
      [
        "Limpar saída da célula",
        () => {
          if (currentCell()) edit(() => clearCell(currentCell()));
        },
      ],
    ],
    Executar: [
      ["Executar célula", () => run(selected), "Ctrl Enter"],
      ["Executar e avançar", runNext, "Shift Enter"],
      [
        "Executar e inserir abaixo",
        async () => {
          if (await run(selected)) insert("rust");
        },
        "Alt Enter",
      ],
      ["Executar todas", allCells],
      ["Executar anteriores", () => runRange(0, selected)],
      ["Da atual até o fim", () => runRange(selected, doc.cells.length)],
      [
        "Depurar célula Rust",
        () =>
          currentCell()?.kind === "rust"
            ? debugCell(currentCell())
            : notice("Selecione uma célula Rust."),
      ],
      ["Limpar todas as saídas", clearOut],
    ],
    Kernel: [
      ["Histórico de execução", runHistory],
      ["Computação e modelos…", () => $("compute").showModal()],
      ["Variáveis do Rust", variables],
      [
        "Interromper e reiniciar",
        () => {
          if (alertRestart()) stopKernel();
        },
      ],
      [
        "Reiniciar e executar tudo",
        () => {
          if (alertRestart()) restartAll();
        },
      ],
    ],
    Ferramentas: [
      ["Pesquisar comandos", palette, "Ctrl K"],
      ["Buscar, substituir e restaurar", openTools],
      [
        "Autocompletar Rust",
        () => {
          if (currentCell()?.kind === "rust") {
            focusAt(selected);
            return completeRust(textArea());
          }
        },
        "Ctrl Espaço",
      ],
      ["Abrir exemplos do Kalmar", () => showPanel("library")],
    ],
    Ajuda: [
      ["Atalhos do teclado", () => $("keys").showModal(), "H"],
      [
        "Manual do notebook",
        () =>
          window.open(
            "https://github.com/roanbrasil/kalmar/blob/main/notebook/README.md",
            "_blank",
            "noopener,noreferrer",
          ),
      ],
      [
        "Referência de Rust",
        () =>
          window.open(
            "https://doc.rust-lang.org/book/",
            "_blank",
            "noopener,noreferrer",
          ),
      ],
      ["Tutorial do Transformer", tutorial],
    ],
  };
}
let activeMenu = null,
  registry;
function closeMenu(restore = false) {
  if (activeMenu) {
    activeMenu.setAttribute("aria-expanded", "false");
    if (restore) activeMenu.focus();
  }
  activeMenu = null;
  $("actions").hidden = true;
}
function commandButton([title, fn, keys], category) {
  const b = el("button", title);
  if (category) b.append(el("small", category));
  else b.setAttribute("role", "menuitem");
  if (keys) b.append(el("kbd", keys));
  b.onclick = () => {
    closeMenu();
    if ($("commands").open) $("commands").close();
    if (!doc?.cells) return;
    try {
      Promise.resolve(fn()).catch(notice);
    } catch (e) {
      notice(e);
    }
  };
  return b;
}
function openMenu(b) {
  if (b === activeMenu) {
    closeMenu();
    return;
  }
  closeMenu();
  activeMenu = b;
  b.setAttribute("aria-expanded", "true");
  const popup = $("actions"),
    rect = b.getBoundingClientRect();
  popup.replaceChildren();
  for (const entry of registry[b.textContent])
    popup.append(entry ? commandButton(entry) : el("hr"));
  popup.hidden = false;
  popup.scrollTop = 0;
  popup.style.top = rect.bottom + 3 + "px";
  popup.style.maxHeight = innerHeight - rect.bottom - 14 + "px";
  popup.style.left =
    Math.max(5, Math.min(rect.left, innerWidth - popup.offsetWidth - 8)) + "px";
  popup.querySelector("button")?.focus({ preventScroll: true });
}
function normalizeQuery(t) {
  return t
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}
function filterCommands() {
  const q = normalizeQuery($("searchCommands").value);
  const root = $("results");
  root.replaceChildren();
  for (const [name, entries] of Object.entries(registry))
    for (const e of entries) {
      if (e && normalizeQuery([name, e[0], e[2]].join(" ")).includes(q))
        root.append(commandButton(e, name));
    }
  if (!root.children.length) root.textContent = "Nenhum comando encontrado.";
  root.scrollTop = 0;
}
function palette() {
  closeMenu();
  $("searchCommands").value = "";
  filterCommands();
  $("commands").showModal();
  $("searchCommands").focus();
}
function navigate(e, container) {
  const buttons = [...container.querySelectorAll("button")],
    idx = buttons.indexOf(e.target);
  if (!buttons.length) return;
  if (["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
    e.preventDefault();
    const pos =
      e.key === "Home"
        ? 0
        : e.key === "End"
          ? buttons.length - 1
          : idx < 0
            ? 0
            : (idx + (e.key === "ArrowDown" ? 1 : -1) + buttons.length) %
              buttons.length;
    buttons[pos].focus();
  }
}
function initWorkspace() {
  document.body.classList.toggle(
    "night",
    localStorage.getItem("kalmar-theme") === "night",
  );
  panel(!narrow.matches && sessionStorage.getItem("kalmar-sidebar") !== "off");
  narrow.addEventListener("change", () => panel(!narrow.matches));
  addEventListener("resize", () => {
    closeMenu();
    reflowEditors();
  });
  document.body.classList.toggle(
    "numbered",
    localStorage.getItem("kalmar-numbers") === "true",
  );
  $("sideNav").firstElementChild.setAttribute("aria-pressed", "true");
  $("labQuery").oninput = (e) => {
    for (const node of [$("tutorial"), ...$("labs").children])
      node.hidden = !normalizeQuery(node.textContent).includes(
        normalizeQuery(e.target.value),
      );
  };
  registry = commands();
  for (const [name, entries] of Object.entries(registry)) {
    const b = el("button", name);
    b.setAttribute("role", "menuitem");
    b.setAttribute("aria-haspopup", "menu");
    b.setAttribute("aria-expanded", "false");
    b.onclick = () => openMenu(b);
    b.onmouseenter = () => {
      if (activeMenu && activeMenu !== b) openMenu(b);
    };
    $("menubar").append(b);
    for (const entry of entries)
      if (entry?.[2]) {
        const row = el("div", entry[0]);
        row.append(el("kbd", entry[2]));
        $("keymap").append(row);
      }
  }
  $("searchCommands").oninput = filterCommands;
  document.addEventListener("pointerdown", (e) => {
    if (!e.target.closest("#actions,#menubar")) closeMenu();
    if (narrow.matches && !e.target.closest("#sidebar,#expandPanel"))
      panel(false);
  });
  addEventListener(
    "keydown",
    (e) => {
      const k = e.key,
        ctrl = e.ctrlKey || e.metaKey;
      if ($("commands").open) {
        if (e.target === $("searchCommands") && k === "Enter") {
          e.preventDefault();
          $("results").querySelector("button")?.click();
        } else navigate(e, $("results"));
        return;
      }
      if (document.querySelector("dialog[open]")) return;
      if (activeMenu || e.target.closest("#menubar")) {
        if (k === "Escape") {
          e.preventDefault();
          closeMenu(true);
          return;
        }
        if (k === "Tab") {
          closeMenu();
          return;
        }
        if (k === "ArrowLeft" || k === "ArrowRight") {
          e.preventDefault();
          let items = [...$("menubar").children],
            index = items.indexOf(activeMenu || e.target);
          const b =
            items[
              (index + (k === "ArrowRight" ? 1 : -1) + items.length) %
                items.length
            ];
          b.focus();
          if (activeMenu) openMenu(b);
          return;
        }
        if (k === "ArrowDown" && !activeMenu) {
          e.preventDefault();
          openMenu(e.target);
          return;
        }
        if (activeMenu) navigate(e, $("actions"));
      }
      if (ctrl && k.toLowerCase() === "k") {
        e.preventDefault();
        palette();
        return;
      }
      if (!doc?.cells) return;
      if (ctrl && k === "/" && e.target.matches("article,textarea")) {
        e.preventDefault();
        toggleComments();
        return;
      }
      if (
        e.altKey &&
        e.target.matches("article,textarea") &&
        ["ArrowUp", "ArrowDown"].includes(k)
      ) {
        e.preventDefault();
        moveSelected(k === "ArrowUp" ? -1 : 1);
      }
    },
    true,
  );
}

function toggleNumbers() {
  const on = document.body.classList.toggle("numbered");
  localStorage.setItem("kalmar-numbers", String(on));
  reflowEditors();
}
function numberLines(t) {
  const wrap = t.closest(".rust-editor");
  if (!wrap) return;
  wrap.querySelector(".gutter")?.remove();
  if (!document.body.classList.contains("numbered")) return;
  // An invisible mirror wraps like the source. Its counters stay on the
  // first visual row even if a long Rust expression occupies several rows.
  const gutter = el("pre");
  gutter.className = "gutter";
  gutter.setAttribute("aria-hidden", "true");
  const lines = t.value.split("\n");
  if (lines.length > 5000) return;
  for (const line of lines) gutter.append(el("span", line || "\u200b"));
  wrap.prepend(gutter);
}
const executions = [];
function recordRun(c, i) {
  executions.unshift({
    source: c.source.slice(0, 8000),
    cell: i + 1,
    number: c.num,
    duration: c.time,
    ok: c.ok,
  });
  if (executions.length > 50) executions.pop();
}
function runHistory() {
  const list = $("runs");
  list.replaceChildren();
  if (!executions.length)
    list.textContent = "Nenhuma célula executada nesta aba.";
  for (const r of executions) {
    const headline = el(
      "summary",
      "[" +
        r.number +
        "]　Célula " +
        r.cell +
        " · " +
        r.duration +
        " ms · " +
        (r.ok ? "OK" : "Erro"),
    );
    const d = el("details");
    d.append(headline, el("pre", r.source));
    list.append(d);
  }
  if (!$("runHistory").open) $("runHistory").showModal();
}
