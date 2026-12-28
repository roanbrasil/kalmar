function colorRust(t) {
  const layer = t.previousElementSibling;
  if (!layer?.classList.contains("syntax")) return;
  layer.replaceChildren();
  const pattern =
    /\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$)|b?r(#+)"[\s\S]*?"\1|b?"(?:\\[\s\S]|[^"\\])*"?|'(?:\\.|[^'\n])'|\b(?:let|mut|pub|fn|struct|impl|enum|type|mod|async|await|const|static|for|while|loop|in|use|as|return|break|continue|if|else|match|move|ref|where|trait|unsafe|true|false|self)\b|\b(?:[A-Z]\w*|[iuf]\d+|usize|isize|str|bool)\b|\b\d[\w]*(?:\.\d+)?|\b[a-z_]\w*!?(?=\s*\()/g;
  let at = 0;
  for (const m of t.value.matchAll(pattern)) {
    const word = m[0];
    layer.append(t.value.slice(at, m.index));
    const span = el("span", word);
    span.className = word.startsWith("/")
      ? "comment"
      : /["']/.test(word)
        ? "literal"
        : /^\d/.test(word)
          ? "number"
          : /^[A-Z]|^([iuf]\d+|usize|isize|str|bool)$/.test(word)
            ? "type"
            : /^\s*\(/.test(t.value.slice(m.index + word.length))
              ? "call"
              : "keyword";
    layer.append(span);
    at = m.index + word.length;
  }
  layer.append(t.value.slice(at) + "\n");
}
async function bindings() {
  const r = await api("vars");
  if (!r.ok) throw Error(r.out);
  const vars = new Map(
    r.out
      .split("\n")
      .map((x) => x.match(/^(?:mut )?([A-Za-z_]\w*):\s*(.+)$/))
      .filter(Boolean)
      .map((m) => [m[1], m[2]]),
  );
  vars.mutable = new Set(Array.from(r.out.matchAll(/^mut ([A-Za-z_]\w*):/gm), m => m[1]));
  return vars;
}
let catalog;
async function completeRust(t, index) {
  const before = t.value.slice(0, t.selectionStart),
    pos = t.selectionStart;
  const match = before.match(/(?:(\w+)(\.|::))?(\w*)$/);
  const [, obj, op, prefix] = match;
  const start = "fn main(){\n" + doc.cells.slice(0, index)
    .filter(c => c.kind === "rust").map(c => c.source).join("\n") + "\n";
  const lines = (start + before).split("\n");
  const [vars, semantic] = await Promise.all([
    bindings().catch(() => new Map()),
    api("lsp", JSON.stringify({
      source: start + t.value + "\n}",
      position: {line: lines.length - 1, character: lines.at(-1).length}
    })).catch(() => []),
  ]);
  if (
    !t.isConnected ||
    t.selectionStart !== pos ||
    t.value.slice(0, pos) !== before
  )
    return;
  const rows = semantic.filter(r => /^[A-Za-z_]\w*$/.test(r.name));
  if (!op)
    for (const [name, signature] of vars)
      rows.push({ name, signature, variable: true });
  const typ = op === "::" ? obj : vars.get(obj);
  if (typ === "Tensor") {
    catalog ??= await api("methods");
    rows.push(...catalog.filter((r) => r.receiver === (op === ".")));
  }
  if (op === "." && typ && /^(Vec<|String$|&.*str$)/.test(typ)) {
    const names = typ.startsWith("Vec<")
      ? "len is_empty iter first last get push pop clear as_slice capacity"
      : "len is_empty chars lines trim split contains starts_with ends_with";
    for (const name of names.split(" ")) rows.push({ name, signature: typ });
  }
  const menu = $("suggest");
  menu.replaceChildren();
  for (const r of rows.filter((r,i) => r.name.startsWith(prefix) && rows.findIndex(v => v.name === r.name) === i)) {
    const b = el("button", r.name + "   ·   " + r.signature);
    b.onclick = () => {
      menu.close();
      t.focus();
      t.setSelectionRange(pos, pos);
      const parens = !r.variable && t.value[pos] !== "(";
      typeText(t, r.name + (parens ? "()" : ""), pos - prefix.length);
      if (parens)
        t.setSelectionRange(t.selectionStart - 1, t.selectionStart - 1);
    };
    menu.append(b);
  }
  if (!menu.children.length)
    return notice(
      "Sem sugestões. Execute a célula que define a variável ou use Tensor::",
    );
  const cancel = el("button", "Cancelar");
  cancel.onclick = () => menu.close();
  menu.append(cancel);
  menu.showModal();
}
function tensorButtons(container, vars) {
  container.replaceChildren();
  for (const [name, typ] of vars) {
    if (typ !== "Tensor") continue;
    const b = el("button", "Inspecionar " + name);
    container.append(b);
    b.onclick = async () => {
      if (busy) return;
      const out = $("stats");
      $("tensorView").showModal();
      out.textContent = "Lendo tensor…";
      setBusy(true);
      try {
        const r = await api(
          "run",
          `{ let t: &Tensor = &${name}; let d=t.data(); let mut lo=f64::INFINITY; let mut hi=f64::NEG_INFINITY; let mut n=0usize; let mut avg=0f64; for &x in d { if x.is_finite() { lo=lo.min(x); hi=hi.max(x); n+=1; avg=avg*((n-1) as f64/n as f64)+x/n as f64; } } println!("Forma {:?} · f64 · {} elementos",t.shape(),t.numel()); if n>0 { println!("Mín {:.5} · média {:.5} · máx {:.5}",lo,avg,hi); } println!("Não finitos {}\\nPrimeiros {} valores\\n{:?}",d.len()-n,d.len().min(32),&d[..d.len().min(32)]); }`,
        );
        out.textContent = r.out;
      } catch (e) {
        out.textContent = String(e);
      } finally {
        setBusy(false);
      }
    };
  }
}
async function debugCell(c) {
  if (busy) return;
  const steps = await api("steps", c.source);
  if (!steps.length) return notice("Célula sem instruções.");
  const dialog = $("debugger"),
    list = $("steps"),
    log = $("debugLog"),
    next = $("step"),
    resume = $("resume");
  let index = 0,
    closed = false;
  list.replaceChildren();
  log.textContent = "";
  const stops = new Set();
  $("stackTrace").textContent = "";
  $("breakLine").value = 1;
  $("stackReplay").onclick = async () => {
    const line = Number($("breakLine").value);
    $("stackTrace").textContent = "GDB…";
    try {
      $("stackTrace").textContent = await api("debug", JSON.stringify({
        source: "fn main(){\n" + c.source + "\n}", line: line + 1
      }));
    } catch (e) {
      $("stackTrace").textContent = e.message;
    }
  };
  steps.forEach(({ line, source }, i) => {
    const b = el("button", line + "   " + source);
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => {
      $("breakLine").value = line;
      if (stops.has(i)) stops.delete(i);
      else stops.add(i);
      b.setAttribute("aria-pressed", String(stops.has(i)));
    };
    list.append(b);
  });
  function mark() {
    [...list.children].forEach((b, i) =>
      b.classList.toggle("current", index === i),
    );
    list.children[index]?.scrollIntoView({ block: "nearest" });
    next.disabled = resume.disabled = index === steps.length;
  }
  async function show() {
    const vars = await bindings();
    if (closed) return;
    $("debugVars").textContent =
      Array.from(vars, ([n, t]) => n + " · " + t).join("\n") ||
      "Nenhuma variável.";
    tensorButtons($("debugTensors"), vars);
  }
  async function advance(many) {
    if (busy || closed) return;
    setBusy(true);
    next.disabled = resume.disabled = true;
    try {
      await inspection;
      if (!(await prepare())) return;
      do {
        if (closed) return;
        const s = steps[index];
        const r = await api("run", s.source);
        if (closed) return;
        log.textContent +=
          "L" + s.line + " · " + (r.out || (r.ok ? "OK" : "Erro")) + "\n";
        log.scrollTop = log.scrollHeight;
        if (!r.ok) break;
        index++;
      } while (many && index < steps.length && !stops.has(index));
      if (index === steps.length) log.textContent += "Fim da célula.\n";
      await show();
    } catch (e) {
      log.textContent += String(e);
    } finally {
      setBusy(false);
      if (!closed) mark();
      else refreshVariables();
    }
  }
  dialog.onclose = () => {
    closed = true;
    if (!busy) refreshVariables();
  };
  next.onclick = () => advance(false);
  resume.onclick = () => advance(true);
  $("debugVars").textContent = "";
  $("debugTensors").replaceChildren();
  next.disabled = resume.disabled = true;
  dialog.showModal();
  try {
    await show();
  } catch (e) {
    log.textContent = String(e);
  } finally {
    if (!closed) mark();
  }
}

async function switchDevice() {
  const gpu = $("device").value === "gpu",
    msg = $("deviceMessage");
  if (busy) {
    msg.textContent = "Aguarde a execução atual.";
    return;
  }
  if (gpu === gpuMode && requestedDevice === $("device").value) {
    msg.textContent = "Este dispositivo já está selecionado.";
    return;
  }
  if (
    !confirm(
      translateUi("Trocar o kernel descarta variáveis e uploads. As células e saídas ficam no documento. Continuar?"),
    )
  )
    return;
  const cancel = $("cancelDevice");
  const start = performance.now();
  const active = gpuMode ? "GPU" : "CPU", target = gpu ? "GPU" : "CPU";
  const progress = () => {
    const seconds = Math.floor((performance.now() - start) / 1000);
    msg.textContent = active + " → " + target + " · " + seconds + " / 15 s";
    if (!busy) statusLabel.textContent = "Rust · " + active + " → " + target + " · " + seconds + "s";
  };
  cancel.hidden = false;
  $("device").disabled = $("applyDevice").disabled = true;
  requestedDevice = gpu ? "gpu" : "cpu";
  const abort = new AbortController();
  let cancelling;
  const stop = () => {
    if (cancelling) return;
    cancel.disabled = true;
    cancelling = fetch("/api/canceldevice", {
      method:"POST", headers:{"x-kalmar-key":key}, signal: AbortSignal.timeout(3000)
    }).then(r => r.json()).then(r => {
      gpuMode = r.gpu;
      requestedDevice = r.preferred;
      $("device").value = requestedDevice;
    }).catch(notice);
    abort.abort();
  };
  cancel.onclick = stop;
  progress();
  const tick = setInterval(progress, 500);
  const deadline = setTimeout(stop, 17000);
  try {
    const response = await fetch("/api/device", {method:"POST", headers:{"x-kalmar-key":key}, body:gpu?"gpu":"cpu", signal:abort.signal});
    if (!response.ok) throw Error(await response.text());
    const r = await response.json();
    epoch++;
    gpuMode = r.gpu;
    requestedDevice = gpuMode ? "gpu" : "cpu";
    $("device").value = requestedDevice;
    serial = 0;
    executions.length = 0;
    $("fileList").replaceChildren();
    preparation = Promise.resolve(true);
    $("variables").textContent = "Nenhuma variável.";
    $("tensors").replaceChildren();
    $("capture").replaceChildren();
    msg.textContent =
      "Kernel pronto. Execute novamente as células para reconstruir o estado.";
  } catch (e) {
    msg.textContent = (abort.signal.aborted ? translateUi("Troca cancelada") : e.message)
      + " · " + translateUi("Kernel ativo") + " · " + active;
    if (!$("compute").open) notice(msg.textContent);
  } finally {
    clearInterval(tick);
    clearTimeout(deadline);
    if (cancelling) await cancelling;
    cancel.hidden = true;
    cancel.disabled = false;
    $("device").disabled = $("applyDevice").disabled = false;
    if (!busy) setBusy(false);
  }
}
let provider = {};
function providerFields() {
  $("customFields").hidden = $("provider").value !== "custom";
}
function loadProvider() {
  try {
    provider = JSON.parse(sessionStorage.getItem("kalmar-destination") || "{}");
  } catch {
    provider = {};
  }
  if (!["custom", "nvidia"].includes(provider.target)) provider = {};
  $("provider").value = provider.target || "";
  providerFields();
  $("modelUrl").value = provider.url || "";
  $("modelName").value = provider.model || "";
}
function saveProvider() {
  const target = $("provider").value,
    url = $("modelUrl").value.trim(),
    model = $("modelName").value.trim();
  if (
    target === "custom" &&
    (!/^https?:\/\//.test(url) || /[?#@]/.test(url) || !model)
  ) {
    $("providerMessage").textContent =
      "Informe a URL HTTP ou HTTPS sem credenciais e o nome do modelo.";
    return;
  }
  provider = target === "custom" ? { target, url, model } : { target };
  sessionStorage.setItem("kalmar-destination", JSON.stringify(provider));
  $("providerMessage").textContent = "Destino salvo nesta aba.";
  document.querySelectorAll("[data-chat]").forEach((b) => b.updateLabel());
}
function chatCard(parent, defaultTarget, prompt) {
  function label(target) {
    return {
      nvidia: "NVIDIA API externa · Nemotron 3 Nano 30B",
      custom: provider.url
        ? provider.model + " · " + provider.url
        : "Configurar servidor",
    }[target];
  }
  const card = el("div"),
    send = el("button"),
    result = el("pre");
  send.dataset.chat = "true";
  send.updateLabel = () =>
    (send.textContent =
      "Enviar para " + label(provider.target || defaultTarget));
  send.updateLabel();
  card.style.padding = "12px";
  card.append(el("pre", prompt), send, result);
  parent.append(card);
  result.hidden = true;
  send.onclick = async () => {
    const target = provider.target || defaultTarget,
      destination = label(target);
    if (target === "custom" && !provider.url) {
      $("compute").showModal();
      $("provider").value = "custom";
      providerFields();
      return;
    }
    if (
      !confirm(
        "Enviar este texto para " +
          destination +
          "?" +
          (target === "nvidia" ? " Pode consumir créditos." : "") +
          "\n\n" +
          prompt,
      )
    )
      return;
    send.disabled = true;
    result.hidden = false;
    result.textContent = "Aguardando resposta…";
    try {
      const reply = await api(
        "chat",
        JSON.stringify({ ...provider, target, prompt }),
      );
      result.textContent =
        reply.model +
        " · " +
        reply.ms +
        " ms" +
        (reply.tokens != null ? " · " + reply.tokens + " tokens" : "") +
        "\n\n" +
        reply.text;
    } catch (e) {
      result.textContent = String(e);
    } finally {
      send.disabled = false;
    }
  };
}

async function verifySpark(button) {
  const host = $("workerHost").value.trim();
  if (!host) { $("workerHost").focus(); return; }
  const report = $("sparkReport");
  button.disabled = true;
  report.textContent = host + " · CUDA…";
  try {
    const result = await api("gpucheck", host);
    localStorage.setItem("kalmar-ssh-host", host);
    report.textContent = result.host + " · " + result.device + "\n" + result.report;
  } catch (error) {
    report.textContent = error.message;
  } finally {
    button.disabled = false;
    button.focus();
  }
}
async function monitorDevice() {
  const panel = $("compute");
  if (panel?.open && !document.hidden) {
    try {
      const {cpu, gpus} = await api("metrics");
      $("utilization").textContent = [
        "CPU " + (cpu ?? "—") + "%",
        ...gpus.map(g => g.name + " · GPU " + (g.load ?? "—") +
          "% · VRAM " + (g.used ?? "—") + " / " + (g.total ?? "—") + " MiB"),
      ].join("  •  ");
    } catch {
      $("utilization").textContent = "CPU / GPU —";
    }
  }
  setTimeout(monitorDevice, 2000);
}
window.addEventListener("load", monitorDevice);

// Snapshots stay in the local session document, outside exported notebook metadata.
function snapshotType(type) {
  if (/^(?:kalmar_tensor::)?(?:nn::)?TrainingState$/.test(type)) return "nn::TrainingState";
  if (/^(?:kalmar_tensor::)?Tensor$/.test(type)) return "Tensor";
  if (/^(?:kalmar_tensor::)?(?:nn::)?Params$/.test(type)) return "nn::Params";
  return null;
}
function validSnapshot({name, type, hex}) {
  return typeof name === "string" && /^[a-zA-Z_]\w*$/.test(name) &&
    (type === "Tensor" || type === "nn::Params" || type === "nn::TrainingState") &&
    typeof hex === "string" && hex.length <= 1048576 &&
    hex.startsWith(type === "Tensor" ? "0101" : type === "nn::Params" ? "0102" : "0103") && /^[0-9a-f]+$/.test(hex);
}
function showSnapshots() {
  const box = $("snapshots");
  box.replaceChildren();
  const list = doc?.snapshots || [];
  if (!list.length) return;
  box.append(el("small", translateUi("Salvos neste exemplo")));
  for (const item of list) {
    if (!item || !validSnapshot(item)) continue;
    const row = el("div");
    const restore = el("button", translateUi("Restaurar") + " " + item.name);
    restore.dataset.restore = item.name;
    restore.title = item.type + " · " + Math.ceil(item.hex.length / 1024) + " KiB";
    restore.onclick = () => snapshotAction(item);
    const remove = el("button", "×");
    remove.title = translateUi("Excluir cópia") + " " + item.name;
    remove.setAttribute("aria-label", remove.title);
    remove.onclick = () => {
      if (busy || !confirm(remove.title + "?")) return;
      doc.snapshots = list.filter(s => s !== item);
      showSnapshots();
      change();
    };
    row.append(restore, remove);
    box.append(row);
  }
}
function snapshotControls(vars) {
  const box = $("capture");
  box.replaceChildren();
  for (const [name, typ] of vars) {
    const type = snapshotType(typ);
    if (!type) continue;
    const button = el("button", translateUi("Salvar") + " " + name);
    button.dataset.capture = name;
    button.onclick = () => snapshotAction({name, type});
    box.append(button);
  }
}
async function snapshotAction(item) {
  if (busy || $("applyDevice").disabled) return;
  const {name, type, hex} = item;
  if (!/^[a-zA-Z_]\w*$/.test(name) || !snapshotType(type)) return;
  const list = doc.snapshots || [];
  const output = $("snapshotMessage");
  const generation = epoch;
  const current = doc.cells;
  setBusy(true);
  output.textContent = "…";
  try {
    await inspection;
    if (!(await prepare())) throw Error(translateUi("Kernel indisponível"));
    const vars = await bindings();
    if (generation !== epoch || current !== doc.cells) return;
    if (hex !== undefined) {
      if (!validSnapshot(item)) throw Error(translateUi("Cópia inválida"));
      if (vars.has(name) && !confirm(translateUi("Substituir variável") + " " + name + "?")) return;
      const qualifier = item.mutable === true ? "mut " : "";
      const result = await api("run", 'let ' + qualifier + name + ': ' + type +
        ' = ' + type + '::from_checkpoint_hex("' + hex + '")?;');
      if (!result.ok) throw Error(result.out);
      await refreshVariables();
      output.textContent = translateUi("Restaurado") + " · " + name;
    } else {
      if (snapshotType(vars.get(name)) !== type) throw Error(translateUi("Tipo incompatível"));
      if (list.some(s => s.name === name) &&
          !confirm(translateUi("Substituir cópia") + " " + name + "?")) return;
      const result = await api("run", 'println!("{}", ' + name + '.checkpoint_hex()?);');
      if (!result.ok) throw Error(result.out);
      const snapshot = {name, type, mutable: type !== "Tensor" || vars.mutable.has(name), hex: result.out.trim()};
      if (!validSnapshot(snapshot)) throw Error(translateUi("Cópia inválida"));
      const updated = [...list.filter(s => s.name !== name), snapshot];
      if (generation !== epoch || current !== doc.cells) return;
      if (new Blob([JSON.stringify({...doc, snapshots: updated})]).size > 15 * 1024 * 1024)
        throw Error(translateUi("Sessão cheia. Exclua uma cópia."));
      doc.snapshots = updated;
      showSnapshots();
      change();
      clearTimeout(timer);
      await save();
      output.textContent = name + " · " + $("saved").textContent;
    }
  } catch (error) {
    output.textContent = error.message;
  } finally {
    if (output.textContent === "…") output.textContent = "";
    setBusy(false);
  }
}

async function trainCell(name, cell, generation) {
  const source = cell.source, cells = doc.cells;
  const check = () => {
    if (generation !== epoch || cells !== doc.cells || cell.source !== source)
      throw Error("Training interrupted");
  };
  const list = doc.snapshots || [];
  const type = "nn::TrainingState";
  const prior = list.find(item => item.name === name);
  if (prior && (prior.type !== type || !validSnapshot(prior)))
    throw Error(translateUi("Cópia inválida"));
  const value = prior ? 'Some(nn::TrainingState::from_checkpoint_hex("' + prior.hex + '")?)' : 'None';
  const init = await api("run", 'let resume_' + name + ': Option<nn::TrainingState> = ' + value + ';');
  check();
  if (!init.ok) throw Error(translateUi("Cópia inválida"));
  const result = await api("run", source);
  check();
  if (!result.ok) return result;
  const capture = await api("run", 'println!("{}", ' + name + '.checkpoint_hex()?);');
  check();
  const item = {name, type, mutable:true, hex:capture.out.trim()};
  if (!capture.ok || !validSnapshot(item)) throw Error(translateUi("Cópia inválida"));
  const snapshots = [...list.filter(s => s.name !== name), item];
  if (new Blob([JSON.stringify({...doc, snapshots})]).size > 15 * 1024 * 1024)
    throw Error(translateUi("Sessão cheia. Exclua uma cópia."));
  doc.snapshots = snapshots;
  showSnapshots();
  return result;
}

async function trainCluster(button) {
  const output = $("clusterResult"), plot = $("clusterChart");
  const nodes = $("clusterNodes").value.trim().split(/\n/).map(line => line.trim().split(/\s+/));
  const steps = Number($("clusterSteps").value);
  plot.replaceChildren();
  if (nodes.length < 1 || nodes.length > 4 || nodes.some(row => row.length !== 2) ||
      !Number.isInteger(steps) || steps < 1 || steps > 128) {
    output.textContent = translateUi("Use 1 a 4 nós e 1 a 128 passos.");
    return;
  }
  button.disabled = $("clusterNodes").disabled = $("clusterSteps").disabled = true;
  output.textContent = translateUi("Treinando nas GPUs…");
  try {
    const file = $("clusterData").files[0];
    if (file && (file.size < 16 || file.size > 65536)) throw Error("UTF-8 · 16–65536 bytes");
    const text = file ? new TextDecoder("utf-8", {fatal:true}).decode(await file.arrayBuffer()) : "";
    const heads = Number($("clusterHeads").value), bf16 = $("clusterBF").checked;
    const checkpoint = $("clusterCheckpoint").value;
    if (checkpoint === "save" && !confirm(translateUi("Criar ou substituir checkpoint") + "?")) {
      output.textContent = "";
      return;
    }
    clusterMetrics();
    const result = await api("cluster", JSON.stringify({nodes,steps,text,heads,bf16,checkpoint,context:Number($("clusterContext").value)}));
    if (checkpoint === "save") $("clusterCheckpoint").value = "resume";
    const losses = result.losses;
    output.textContent = result.ranks + " GPUs · " + result.context + " ctx · " + result.ms + " ms · " +
      losses[0].toFixed(5) + " → " + losses.at(-1).toFixed(5) + " · " +
      translateUi(!text && !bf16 ? "Erro máximo vs. CPU" : "Erro inicial vs. CPU") + " " + result.maxError.toExponential(2) +
      " · " + result.total + " " + translateUi("Passos") + " · BPE " + result.merges +
      " · " + result.tokens + " tokens · KV → #" + result.prediction + " " + JSON.stringify(result.piece);
    chart(plot, {title:"Transformer", encoding:{x:{title:translateUi("Passos")},y:{title:translateUi("Entropia cruzada")}},
      data:{values:losses.map((y,i)=>({x:result.total-steps+i+1,y}))}});
  } catch (error) {
    output.textContent = error.message;
  } finally {
    button.disabled = $("clusterNodes").disabled = $("clusterSteps").disabled = false;
  }
}

async function clusterMetrics() {
  const button = $("clusterMonitor");
  if (button.disabled) return;
  const hosts = $("clusterNodes").value.trim().split(/\n/).map(row => row.trim().split(/\s+/)[0]);
  if (!hosts[0] || hosts.length > 4) return;
  button.disabled = true;
  try {
    $("clusterStats").textContent = (await Promise.all(hosts.map(async host => {
      try {
        const r = await api("node-metrics",host);
        return host + " · " + r.device + " · " + (r.gpu ?? "—") + "% · " +
          (r.temperature ?? "—") + " °C · " + (r.memory === null ? "VRAM —" : r.memory + " MiB");
      } catch (error) { return host + " · " + error.message; }
    }))).join("\n");
  } finally {
    button.disabled = false;
    if ($("clusterTrain").disabled && $("compute").open) setTimeout(clusterMetrics, 4000);
  }
}

function decoderDevice() {
  const remote = $("decoderBackend").value === "cuda";
  const tensor = $("decoderBackend").value === "tensor";
  $("decoderRemote").hidden = !remote;
  $("decoderTensor").hidden = !tensor;
  $("decoderCompare").hidden = !(remote || tensor);
  $("decoderHost").required = remote;
  $("decoderExtended").disabled = remote || tensor;
  if (remote || tensor) $("decoderExtended").checked = true;
}

function decoderMetrics(results) {
  const table = document.createElement("table");
  function row(values) {
    const line = table.insertRow();
    for (const value of values) line.insertCell().textContent = value;
  }
  row(["Backend", translateUi("Latência"), "tok/s", "CUDA", "KV", "SSH", translateUi("Memória livre / total")]);
  for (const r of results) {
    const g = r.cuda;
    const gib = bytes => (bytes / 2 ** 30).toFixed(1);
    row([g ? "CUDA · " + r.host : "CPU", r.latencyMs.toFixed(2) + " ms", r.tokensPerSecond.toFixed(1),
      g ? (g.deviceMicros / 1000).toFixed(2) + " ms" : "—",
      g ? translateUi(g.cacheHit ? "Reutilizado" : "Novo") : "—",
      g ? translateUi(g.connectionReused ? "Reutilizado" : "Novo") + " · " + g.requestBytes + " B" : "—",
      g ? gib(g.freeBytes) + " / " + gib(g.totalBytes) + " GiB" : "—"]);
  }
  $("decoderMetrics").replaceChildren(table);
}

async function generateText(button, compare = false) {
  const summary = $("decoderSummary");
  const output = $("decoderText");
  const count = $("decoderCount");
  const prompt = $("decoderPrompt");
  const remote = $("decoderBackend").value === "cuda";
  if (!count.reportValidity() || !count.value || (remote && !$("decoderHost").reportValidity())) return;
  const host = remote ? $("decoderHost").value.trim() : undefined;
  output.textContent = "";
  $("decoderMetrics").replaceChildren();
  const controls = [count, prompt, $("weightFile"), $("weightReset"), $("tensorNodes"), $("decoderRun"), $("decoderCompare"), $("decoderBackend"), $("decoderHost"), $("decoderExtended")];
  controls.forEach(control => control.disabled = true);
  try {
    const file = $("weightFile").files[0];
    if (file && (file !== selectedWeights?.file || !selectedWeights.data)) throw Error(translateUi("Somente inspeção"));
    const weights = file ? selectedWeights.data : undefined;
    if ($("decoderBackend").value === "tensor") {
      summary.textContent = "CUDA · NCCL…";
      const nodes = $("tensorNodes").value.trim().split(/\n/).map(line => line.trim().split(/\s+/));
      const input = {prompt:prompt.value, count:Number(count.value), weights};
      const r = await api("tensor-generate", JSON.stringify({...input, nodes}));
      output.textContent = r.text;
      summary.textContent = r.shards.length + " GPUs · NCCL · " + r.ids.length + " tokens · " + r.latencyMs.toFixed(1) + " ms";
      for (const shard of r.shards) {
        const line = document.createElement("div");
        line.textContent = shard.host + " · IDs " + shard.start + "–" + (shard.end - 1) +
          " · " + translateUi("Colunas") + " " + shard.columnStart + "–" + (shard.columnEnd - 1) +
          " · " + translateUi("Parâmetros") + " " + shard.parameters;
        $("decoderMetrics").append(line);
      }
      if (compare) {
        const cpu = await api("generate", JSON.stringify({...input, extended:true}));
        const matches = r.ids.filter((id, i) => cpu.ids[i] === id).length;
        summary.textContent += " · CPU " + cpu.latencyMs.toFixed(1) + " ms · " + translateUi("IDs iguais") + " " + matches + "/" + r.ids.length;
      }
      return;
    }
    const results = [];
    for (const target of compare ? [undefined, host, host] : [host]) {
      summary.textContent = target === undefined ? "CPU…" : "CUDA · SSH…";
      const r = await api("generate", JSON.stringify({prompt:prompt.value, count:Number(count.value),
        weights, host:target, extended:compare || $("decoderExtended").checked}));
      results.push(r);
      decoderMetrics(results);
    }
    const r = results.at(-1);
    summary.textContent = (r.host ? "CUDA · " + r.host : "CPU") + " · " + translateUi("Passos") + " " + r.step + " · " +
      r.promptTokens + " → " + r.ids.length + " tokens · " + r.context + " ctx";
    if (compare) {
      const matches = r.ids.filter((id, i) => results.every(run => run.ids[i] === id)).length;
      summary.textContent += " · " + translateUi("IDs iguais") + " " + matches + "/" + r.ids.length;
    }
    output.textContent = r.text;
  } catch (error) {
    summary.textContent = error.message;
  } finally {
    controls.forEach(control => control.disabled = false);
    decoderDevice();
  }
}

async function runDecoderBatch() {
  const status = $("batchStatus"), output = $("batchRows"), stop = $("batchStop");
  const prompts = $("batchPrompts").value.split("\n").filter(line => line.trim());
  const hosts = $("batchDevice").value === "cuda" ? $("batchHosts").value.split(",").map(h => h.trim()) : [];
  const count = Number($("batchCount").value);
  if (!$("batchCount").reportValidity()) return;
  if (!prompts.length || prompts.length > 16 || hosts.length > 4 || hosts.length > prompts.length || hosts.includes("")) {
    status.textContent = "1–16 prompts · 1–4 SSH hosts · prompts ≥ hosts";
    return;
  }
  const abort = new AbortController();
  stop.onclick = () => abort.abort();
  const controls = ["batchDevice", "batchHosts", "batchCount", "batchPrompts", "batchRun"];
  controls.forEach(id => $(id).disabled = true);
  stop.disabled = false;
  output.replaceChildren();
  const rows = prompts.map((_, index) => {
    const row = document.createElement("section");
    const label = document.createElement("strong"), text = document.createElement("pre");
    label.textContent = "#" + (index + 1) + " · " + (hosts[index % hosts.length] || "CPU");
    text.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere";
    row.append(label, text);
    output.append(row);
    return {text, label, title:label.textContent};
  });
  let finished = 0, errors = 0;
  status.textContent = "0 / " + prompts.length;
  try {
    const response = await fetch("/api/generate-stream", {method:"POST", headers:{"x-kalmar-key":key},
      signal:abort.signal, body:JSON.stringify({hosts, prompts, count})});
    if (!response.ok) throw Error(await response.text());
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.index === undefined) throw Error(event.error);
        const row = rows[event.index];
        row.text.textContent = event.error || event.text;
        if (event.error) errors++;
        row.label.textContent = row.title + (event.error ? " · ⚠" :
          " · " + event.ids.length + "/" + count + " tokens · " + Math.round(event.elapsedMs) + " ms");
        if (event.done) finished++;
        status.textContent = finished + " / " + prompts.length + (errors ? " · ⚠ " + errors : "");
      }
    }
    if (finished !== prompts.length) throw Error(translateUi("Lote incompleto"));
  } catch (error) {
    status.textContent = abort.signal.aborted ? translateUi("Lote interrompido") : error.message;
  } finally {
    stop.disabled = true;
    stop.onclick = null;
    controls.forEach(id => $(id).disabled = false);
  }
}

let selectedWeights;
function resetWeights() {
  $("weightFile").value = "";
  inspectWeights();
}

async function inspectWeights() {
  const file = $("weightFile").files[0];
  const status = $("weightStatus"), preview = $("weightPreview");
  selectedWeights = null;
  preview.hidden = true;
  preview.textContent = status.textContent = "";
  if (!file) return;
  try {
    const prefix = new DataView(await file.slice(0, 8).arrayBuffer());
    const length = Number(prefix.getBigUint64(0, true));
    if (length > 16 * 1024 * 1024) throw Error("SafeTensors header > 16 MiB");
    if (!length || length + 8 > file.size) throw Error();
    const header = JSON.parse(await file.slice(8, 8 + length).text());
    const lines = [];
    const spans = [];
    for (const [name, t] of Object.entries(header)) {
      if (name === "__metadata__") continue;
      if (typeof t.dtype !== "string" || !Array.isArray(t.shape) ||
          !t.shape.every(n => Number.isSafeInteger(n) && n >= 0) ||
          !Array.isArray(t.data_offsets) || t.data_offsets.length !== 2 ||
          !t.data_offsets.every(Number.isSafeInteger)) throw Error();
      spans.push(t.data_offsets);
      if (lines.length < 100) lines.push(name + "  " + t.dtype + "  [" + t.shape.join(", ") + "]");
    }
    let offset = 0;
    for (const [start, end] of spans.sort((a,b) => a[0]-b[0] || a[1]-b[1])) {
      if (start !== offset || end < start) throw Error();
      offset = end;
    }
    if (offset + 8 + length !== file.size) throw Error();
    const portable = file.size <= 65536 && typeof header.__metadata__?.["kalmar.decoder.v1"] === "string";
    const data = portable ? (await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    })) : null;
    if (file !== $("weightFile").files[0]) return;
    selectedWeights = {file, data};
    preview.textContent = lines.join("\n") + (spans.length > lines.length ? "\n…" : "");
    preview.hidden = false;
    status.textContent = (portable ? "kalmar.decoder.v1" : translateUi("Somente inspeção")) +
      " · " + spans.length + " tensors · " + file.size.toLocaleString() + " B";
  } catch (error) {
    if (file === $("weightFile").files[0]) status.textContent = translateUi("Cabeçalho inválido") + " · SafeTensors";
  }
}

async function exportWeights() {
  try {
    const response = await api("export-weights");
    const bytes = Uint8Array.from(atob(response.weights), c => c.charCodeAt(0));
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([bytes]));
    link.download = "kalmar-decoder.safetensors";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  } catch (error) {
    $("weightStatus").textContent = error.message;
  }
}

async function completeLocal() {
  const prompt = $("localPrompt"), count = $("localCount"), run = $("localRun");
  const stop = $("localStop"), status = $("localProgress"), output = $("localText");
  if (!prompt.reportValidity() || !count.reportValidity()) return;
  const abort = new AbortController();
  stop.onclick = () => abort.abort();
  stop.disabled = false;
  run.disabled = prompt.disabled = count.disabled = true;
  output.textContent = "";
  status.textContent = translateUi("Carregando modelo local…");
  try {
    const response = await fetch("/api/local-complete", {
      method:"POST", signal:abort.signal, headers:{"x-kalmar-key":key},
      body:JSON.stringify({prompt:prompt.value, count:Number(count.value)})
    });
    if (!response.ok) throw Error(await response.text());
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) throw Error("Incomplete model response");
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.error) throw Error(event.error);
        if (event.done) {
          const r = event.result;
          output.textContent = r.text;
          status.textContent = r.model + " · CPU · " + r.input + " → " + r.ids.length +
            " tokens · " + (r.elapsed_ms / 1000).toFixed(2) + " s · " +
            (1000 * r.ids.length / r.elapsed_ms).toFixed(2) + " tok/s";
          return;
        }
        status.textContent = "CPU · " + event.tokens + "/" + count.value + " tokens";
        output.textContent = event.text;
      }
    }
  } catch (error) {
    status.textContent = abort.signal.aborted ? translateUi("Geração interrompida") : error.message;
  } finally {
    stop.onclick = null;
    stop.disabled = true;
    run.disabled = prompt.disabled = count.disabled = false;
  }
}
