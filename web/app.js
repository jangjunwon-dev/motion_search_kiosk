/* 모션인식 탐색 키오스크 — 화면 쪽 로직 (패스트푸드 비접촉 주문, 실제 세로형 키오스크 흐름)
 *
 * 화면 흐름 (실제 패스트푸드 키오스크와 같은 5단계)
 *   시작(매장식사/포장주문) → ①포장·매장 선택 ②메뉴선택(+옵션) ③주문확인 ④결제하기 ⑤결제완료
 *
 * 서버(WebSocket /ws)에서 오는 이벤트
 *   cursor {x,y}   : 손 커서 이동 (0~1 정규화) — 키오스크 화면(세로 틀) 안에 대응
 *   click          : 가리키다 주먹 → 커서 아래 버튼 클릭
 *   swipe {direction: left|right} : 손바닥 좌우 쓸기 → 메뉴 화면에서 카테고리 넘김
 *   hold {gesture, progress}      : 👍/👎/✌️ 유지 중 게이지
 *   confirm / back / home         : 유지형 명령 완료
 *   hand_lost                     : 손이 사라짐
 *   status                        : FPS·지연시간·손 박스·관절점
 *
 * 카메라·모델이 없어도 개발할 수 있게 마우스·키보드로 같은 동작을 흉내냅니다.
 *   마우스 이동 = 커서, 클릭 = 선택, ←/→ = 스와이프, Enter = 확인, Backspace = 뒤로, H = 처음, P = 카메라 패널
 */
"use strict";

const DWELL_CLICK = false;      // 가만히 가리키면 자동 클릭 (꺼 둠: 가리키는 중에 실수로 눌리지 않게, ✊ 주먹으로만 선택)
const DWELL_MS = 1500;          // 자동 클릭을 켤 때 기다리는 시간
const IDLE_MS = 60000;          // 입력이 없으면 처음 화면으로 (상단에 남은 시간 표시)
const PER_PAGE = 6;             // 메뉴판 한 페이지 카드 수 (3 × 2) — 3줄이면 아래 장바구니에 가려져서 2줄 + 넘김 버튼
const STEPS = ["start", "menu", "confirm", "pay", "done"];  // 단계 표시 순서

const $ = (id) => document.getElementById(id);
const state = {
  content: null,
  screen: "start",
  place: null,        // dine(매장식사) / takeout(포장) / delivery(배달 — 배달 가격, 배달 안 되는 메뉴는 숨김)
  images: new Set(),  // web/content/images/ 에 사진이 있는 메뉴 id (없으면 이모지)
  cat: null,          // 현재 카테고리
  page: 0,
  sheet: null,        // 옵션 화면에서 고르는 중인 메뉴 {item, option}
  cursor: { x: 0.5, y: 0.5, visible: false },
  hoverEl: null,
  hoverSince: 0,
  lastInput: Date.now(),
  cart: [],           // [{key, title, emoji, option, price, qty}]
  orderNo: 100 + Math.floor(Math.random() * 800),
};

// won(), t(), L() 은 i18n.js (언어별 가격 표기·문구)
const num = (n) => n.toLocaleString("en-US");

/* ------------------------------------------------------------ 콘텐츠 */
async function loadContent() {
  const res = await fetch("content/kiosk_content.json");   // 상대 경로 → 서버·GitHub Pages 둘 다 동작
  state.content = await res.json();
  state.itemById = {};
  state.content.categories.forEach((c) => c.items.forEach((it) => { if (it.id) state.itemById[it.id] = it; }));
  await loadImageList();
  renderLangText();
}

// 메뉴 사진: web/content/images/<메뉴 id>.jpg|png|webp (저장소에는 올리지 않는 폴더, .gitignore)
// 서버 모드는 /api/menu-images 가 폴더 목록을 줌, 없으면 images/index.json(파일 이름 목록)을 찾아봄
async function loadImageList() {
  for (const url of ["/api/menu-images", "content/images/index.json"]) {
    try {
      const r = await fetch(url);
      if (!r.ok) continue;
      const files = await r.json();
      state.imageFile = {};
      files.forEach((f) => { const id = f.replace(/\.[^.]+$/, ""); state.imageFile[id] = f; state.images.add(id); });
      return;
    } catch (e) { /* 사진 없음 → 이모지 */ }
  }
}

// 메뉴 그림: 사진이 있으면 사진, 없으면 이모지
function pic(item, fallback) {
  if (item && item.id && state.images.has(item.id)) {
    return `<img class="menu-photo" src="content/images/${encodeURIComponent(state.imageFile[item.id])}" alt="">`;
  }
  return (item && item.emoji) || fallback || "";
}

// 언어에 따라 바뀌는 콘텐츠 글자 (제목·카테고리 이름) — 언어를 바꿀 때마다 다시 그림
function renderLangText() {
  applyStaticText();
  $("kiosk-title").textContent = L(state.content, "title");
  $("kiosk-sub").textContent = L(state.content, "subtitle");
  const rail = $("rail");
  rail.innerHTML = "";
  state.content.categories.forEach((c) => {
    const el = document.createElement("button");
    el.className = "rail-btn target";
    el.dataset.action = "open-cat";
    el.dataset.id = c.id;
    el.innerHTML = `<span class="ri">${c.icon}</span><span>${L(c, "name")}</span>`;
    el.classList.toggle("on", state.cat && state.cat.id === c.id);
    rail.appendChild(el);
  });
}

/* ------------------------------------------------------------ 화면 전환 */
function show(screen) {
  state.screen = screen;
  document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.id === "screen-" + screen));
  $("kiosk").dataset.screen = screen;
  // 단계 표시: 지금 단계까지 체크
  const cur = STEPS.indexOf(screen);
  document.querySelectorAll(".step").forEach((el, i) => {
    el.classList.toggle("done", i < cur);
    el.classList.toggle("cur", i === cur);
  });
  renderCartPanel();
}

// keepCart: 처음으로·뒤로 = 담은 메뉴 유지 (장바구니 버튼으로 다시 들어감)
//           주문 완료·1분 무입력 = 다음 손님이니 비움 + 한국어로
function goStart(keepCart = false) {
  closeSheet();
  if (!keepCart) {
    if (LANG !== "ko") setLang("ko");   // 다음 손님은 한국어부터 (실제 키오스크처럼)
    state.cart = [];
    state.place = null;
  }
  show("start");
}

function goMenu(catId) {
  const id = catId || (state.cat ? state.cat.id : state.content.categories[0].id);
  openCategory(id);
  show("menu");
}

function openCategory(id, slide) {
  state.cat = state.content.categories.find((c) => c.id === id);
  state.page = 0;
  document.querySelectorAll(".rail-btn").forEach((b) => b.classList.toggle("on", b.dataset.id === id));
  renderGrid(slide);
}

// 지금 주문 방식에서 보이는 메뉴 (배달이면 배달 가격이 있는 메뉴만, 도움말 같은 안내는 항상)
function visibleItems(cat = state.cat) {
  if (state.place !== "delivery") return cat.items;
  return cat.items.filter((it) => !it.price || it.delivery_price);
}

function pageCount() {
  return Math.max(1, Math.ceil(visibleItems().length / PER_PAGE));
}

/* ------------------------------------------------------------ 가격 (주문 방식·구성·옵션) */
// kind: 단품 / 세트 / 콤보. 배달은 배달 단품 가격, 세트·콤보는 '매장 가격 + 배달 단품 차액'(페이지에 없어 계산)
function basePrice(item, kind = "단품") {
  const extra = state.place === "delivery" && item.delivery_price ? item.delivery_price - item.price : 0;
  if (kind === "세트") return item.set_price + extra;
  if (kind === "콤보") return item.combo_price + extra;
  return item.price + extra;
}

const OPT = () => state.content.options || {};
const optName = (o) => (o.item ? L(state.itemById[o.item], "title") : L(o, "name"));
const findOpt = (grp, key) => (OPT()[grp] || []).find((o) => (o.item || o.id) === key);
const isBurger = (it) => state.cat && state.cat.id === "burger" && !(it.tags || []).includes("팩");

// 고른 옵션까지 더한 1개 가격
function linePrice(sel) {
  const { item, option, bun, dessert, drink, toppings } = sel;
  if (!item.price) return 0;
  let p = basePrice(item, option);
  if (bun) p += (findOpt("bun", bun) || { extra: 0 }).extra;
  if (option === "세트") {
    p += (findOpt("set_dessert", dessert) || { extra: 0 }).extra;
    p += (findOpt("set_drink", drink) || { extra: 0 }).extra;
  }
  Object.entries(toppings || {}).forEach(([id, n]) => { p += (findOpt("toppings", id) || { extra: 0 }).extra * n; });
  return p;
}

// 옵션 요약 (장바구니·주문확인 아래 줄)
function optionLines(sel) {
  const out = [];
  if (sel.bun && sel.bun !== "plain") out.push(optName(findOpt("bun", sel.bun)));
  if (sel.option === "세트") {
    out.push(optName(findOpt("set_dessert", sel.dessert)));
    out.push(optName(findOpt("set_drink", sel.drink)));
  }
  Object.entries(sel.toppings || {}).forEach(([id, n]) => { if (n) out.push(`${t("topping")} ${optName(findOpt("toppings", id))} ×${n}`); });
  return out;
}

// 메뉴판: 3열 카드 (그림 · 이름 · 가격~)
function renderGrid(slide) {
  const grid = $("grid");
  grid.innerHTML = "";
  const start = state.page * PER_PAGE;
  const items = visibleItems();
  items.slice(start, start + PER_PAGE).forEach((it, i) => {
    const el = document.createElement("button");
    el.className = "menu-card target";
    el.dataset.action = "open-item";
    el.dataset.index = start + i;
    const badge = it.tags && it.tags.includes("인기") ? `<span class="mc-badge">BEST</span>` : "";
    const price = it.price ? `${won(basePrice(it))}${it.set_price ? " ~" : ""}` : t("info");
    el.innerHTML = `${badge}<span class="mc-img">${pic(it, state.cat.icon)}</span>`
      + `<span class="mc-name">${L(it, "title")}</span><span class="mc-price">${price}</span>`;
    grid.appendChild(el);
  });
  $("pager").textContent = `${state.page + 1} / ${pageCount()}`;
  if (slide) {
    grid.classList.remove("slide-left", "slide-right");
    void grid.offsetWidth;
    grid.classList.add(slide === "next" ? "slide-left" : "slide-right");
  }
}

/* ------------------------------------------------------------ 옵션 선택 (화면 전체를 덮는 시트) */
function openItem(index) {
  const it = visibleItems()[index];
  const o = OPT();
  state.sheet = {
    item: it, option: it.price ? "단품" : null,
    bun: it.bun ? "plain" : null,
    dessert: o.set_dessert ? (o.set_dessert[0].item) : null,
    drink: o.set_drink ? (o.set_drink[0].item) : null,
    toppings: {}, page: { set_dessert: 0, set_drink: 0 },
  };
  renderSheet();
  $("sheet").classList.add("show");
}

const OPT_PER_PAGE = 4;   // 옵션 한 줄 카드 수 (손동작으로 누르기 좋게 크게, 나머지는 ◀ ▶)

// 옵션 화면 그리기 (언어를 바꿔도 다시 그릴 수 있게 따로)
function renderSheet() {
  const sh = state.sheet;
  const it = sh.item;
  $("sh-emoji").innerHTML = pic(it, state.cat.icon);
  $("sh-name").textContent = L(it, "title");
  $("sh-price").textContent = it.price ? `${won(basePrice(it))}${it.set_price ? " ~" : ""}` : "";
  $("sh-desc").textContent = L(it, "body");
  const box = $("sh-options");
  if (!it.price) {
    box.innerHTML = `<div class="opt-info">${L(it, "subtitle") || ""}</div>`;  // 도움말 등 가격 없는 안내
    $("sh-add").textContent = L(it, "action") || t("ok");
    return updateSheet();
  }
  let html = "";
  // ① 구성: 단품 / 세트 / 콤보
  if (it.set_price || it.combo_price) {
    const base = basePrice(it);
    let row = optCard("opt", "단품", "🍔", t("burger_only"), 0, sh.option === "단품");
    if (it.combo_price) row += optCard("opt", "콤보", "🍔🥤", t("combo"), basePrice(it, "콤보") - base, sh.option === "콤보");
    if (it.set_price) row += optCard("opt", "세트", "🍔🍟🥤", t("set"), basePrice(it, "세트") - base, sh.option === "세트");
    html += group(t("set_choice"), t("required"), row, `<p class="og-note">${L(state.content, "set_desc") || ""}</p>`);
  } else {
    html += group(t("quantity"), t("basic"), optCard("opt", "단품", it.emoji || "🛒", t("one_piece"), 0, true));
  }
  // ② 빵 (버터번)
  if (it.bun && OPT().bun) {
    html += group(t("bun_choice"), t("required"),
      OPT().bun.map((o) => optCard("bun", o.id, "🍞", optName(o), o.extra, sh.bun === o.id)).join(""));
  }
  // ③ 세트 구성 바꾸기 (디저트·음료)
  if (sh.option === "세트") {
    html += pagedGroup("set_dessert", t("set_dessert"), sh.dessert);
    html += pagedGroup("set_drink", t("set_drink"), sh.drink);
  }
  // ④ 토핑 (버거만, 여러 개)
  if (isBurger(it) && OPT().toppings) {
    html += group(t("topping"), t("optional"), OPT().toppings.map((o) => {
      const n = sh.toppings[o.id] || 0;
      return `<div class="top-card${n ? " on" : ""}"><span class="tc-icon">${o.emoji || ""}</span>`
        + `<span class="tc-name">${optName(o)}</span><span class="tc-price">+${won(o.extra)}</span>`
        + `<span class="tc-qty"><button class="target q" data-action="top-dec" data-id="${o.id}">−</button>`
        + `<b>${n}</b><button class="target q" data-action="top-inc" data-id="${o.id}">+</button></span></div>`;
    }).join(""), "", "og-row tops");
  }
  box.innerHTML = html;
  box.scrollTop = 0;
  // 묶음이 3개 이상이면 작은 배치 (한 화면에 다 보이게)
  $("sheet").classList.toggle("many", box.querySelectorAll(".opt-group").length >= 3);
  $("sh-add").textContent = t("add_to_order");
  updateSheet();
}

function group(title, badge, row, after = "", rowClass = "og-row") {
  return `<div class="opt-group"><div class="og-title">${title} <em class="${badge === t("optional") ? "opt" : ""}">${badge}</em></div>`
    + `<div class="${rowClass}">${row}</div>${after}</div>`;
}

// 세트 디저트·음료: 4개씩 보여 주고 ◀ ▶ 로 넘김 (지금 고른 것은 항상 맨 앞에 표시)
function pagedGroup(grp, title, chosen) {
  const list = OPT()[grp] || [];
  const pages = Math.max(1, Math.ceil(list.length / OPT_PER_PAGE));
  const pg = Math.min(state.sheet.page[grp] || 0, pages - 1);
  const cards = list.slice(pg * OPT_PER_PAGE, (pg + 1) * OPT_PER_PAGE).map((o) => {
    const it = state.itemById[o.item];
    return optCard(grp, o.item, pic(it), optName(o), o.extra, chosen === o.item);
  }).join("");
  const nav = `<button class="target og-nav" data-action="opt-page" data-grp="${grp}" data-dir="-1"${pg ? "" : " disabled"}>◀</button>`
    + cards
    + `<button class="target og-nav" data-action="opt-page" data-grp="${grp}" data-dir="1"${pg < pages - 1 ? "" : " disabled"}>▶</button>`;
  return group(`${title} <small>${pg + 1}/${pages}</small>`, t("change_ok"), nav);
}

// action: opt(단품/세트/콤보) · bun · set_dessert · set_drink — value: 내부 값, label: 화면 글자
function optCard(action, value, icon, label, extra, on) {
  return `<button class="opt-card target${on ? " on" : ""}" data-action="${action}" data-value="${value}">`
    + `<span class="oc-icon">${icon}</span><span class="oc-name">${label}</span>`
    + `<span class="oc-price">+${won(extra)}</span></button>`;
}

function sheetPrice() { return state.sheet ? linePrice(state.sheet) : 0; }

function updateSheet() {
  const sh = state.sheet;
  const { item, option } = sh;
  if (!item.price) { $("sh-chosen").innerHTML = ""; $("sh-total").textContent = "-"; return; }
  const head = option === "세트" ? "🍔🍟🥤 " + t("set") : option === "콤보" ? "🍔🥤 " + t("combo")
    : "🍔 " + (item.set_price ? t("burger_only") : t("one_piece"));
  $("sh-chosen").innerHTML = [head, ...optionLines(sh)].map((x) => `<span class="chip">${x}</span>`).join("");
  $("sh-total").textContent = won(sheetPrice());
}

function closeSheet() {
  $("sheet").classList.remove("show", "many");
  state.sheet = null;
}

/* ------------------------------------------------------------ 장바구니 */
function cartTotal() { return state.cart.reduce((s, c) => s + c.price * c.qty, 0); }
function cartCount() { return state.cart.reduce((s, c) => s + c.qty, 0); }

function addToCart(sel) {
  const { item, option } = sel;
  const tops = Object.entries(sel.toppings || {}).filter(([, n]) => n).sort();
  const key = [item.id, option, sel.bun, option === "세트" ? sel.dessert : "", option === "세트" ? sel.drink : "",
    tops.map(([id, n]) => id + n).join("")].join(":");
  const line = state.cart.find((c) => c.key === key);
  const entry = { key, item, option, bun: sel.bun, dessert: sel.dessert, drink: sel.drink,
    toppings: Object.fromEntries(tops), set: !!(item.set_price || item.combo_price), price: linePrice(sel), qty: 1 };
  if (line) line.qty++;
  else state.cart.push(entry);
  toast(t("toast_added", { name: lineName(entry) }));
  renderCartPanel(true);
}

function changeQty(key, delta) {
  const line = state.cart.find((c) => c.key === key);
  if (!line) return;
  line.qty += delta;
  if (line.qty <= 0) state.cart = state.cart.filter((c) => c !== line);
  renderCartPanel();
  if (state.screen === "confirm") renderConfirm();
}

// 장바구니 줄 이름 — 메뉴 원본(item)을 들고 있어서 언어를 바꾸면 이름도 바뀜
const optLabel = (o) => (o === "세트" ? t("set") : o === "콤보" ? t("combo") : t("single"));
const lineName = (c) => `${L(c.item, "title")}${c.set ? " " + optLabel(c.option) : ""}`;

// 메뉴 화면 아래 회색 장바구니 패널: 주문수 · 총 주문금액 · 담은 메뉴 카드(−/+)
function renderCartPanel(bump) {
  $("cp-count").textContent = cartCount();
  // 오른쪽 위 장바구니 버튼 (주문 화면) · 처음 화면 장바구니 버튼 (담은 게 있을 때만)
  document.querySelectorAll(".cart-n").forEach((el) => { el.textContent = cartCount(); });
  $("cart-btn").classList.toggle("has", cartCount() > 0);
  $("cart-float").classList.toggle("show", cartCount() > 0);
  $("cp-total").textContent = won(cartTotal());
  const list = $("cp-list");
  list.innerHTML = state.cart.length ? "" : `<div class="cp-empty">${t("cart_empty")}</div>`;
  state.cart.forEach((c) => {
    const el = document.createElement("div");
    el.className = "cp-item";
    el.innerHTML = `<span class="cpi-img">${pic(c.item)}</span><span class="cpi-name">${lineName(c)}</span>`
      + `<span class="cpi-price">${won(c.price * c.qty)}</span>`
      + `<span class="cpi-qty"><button class="target q" data-action="dec" data-key="${c.key}">−</button>`
      + `<b>${c.qty}</b><button class="target q" data-action="inc" data-key="${c.key}">+</button></span>`;
    list.appendChild(el);
  });
  $("pay-btn").disabled = !state.cart.length;
  if (bump) { const p = $("cartpanel"); p.classList.remove("bump"); void p.offsetWidth; p.classList.add("bump"); }
}

// ③ 주문확인
function renderConfirm() {
  const list = $("cf-list");
  list.innerHTML = "";
  if (!state.cart.length) list.innerHTML = `<div class="cp-empty">${t("confirm_empty")}</div>`;
  state.cart.forEach((c) => {
    const row = document.createElement("div");
    row.className = "cf-row";
    const opts = optionLines(c);
    const sub = opts.length ? `<div class="cf-sub">${opts.map((x) => `<span>- ${x}</span><span>1</span>`).join("")}</div>` : "";
    row.innerHTML = `<span class="cf-img">${pic(c.item)}</span>`
      + `<div class="cf-main"><div class="cf-top"><b>${lineName(c)}</b>`
      + `<span class="cf-qty"><button class="target q" data-action="dec" data-key="${c.key}">−</button>`
      + `<b>${c.qty}</b><button class="target q" data-action="inc" data-key="${c.key}">+</button></span>`
      + `<span class="cf-price">${won(c.price * c.qty)}</span></div>${sub}</div>`;
    list.appendChild(row);
  });
  $("cf-total").textContent = won(cartTotal());
  $("cf-pay").disabled = !state.cart.length;
}

// ④ QR 결제 → ⑤ 결제완료 (수업용 데모: QR 에는 주문 정보 글자만, 실제 결제 없음)
//    휴대폰으로 찍으면 주문번호·금액 글자가 보임. PAY_WAIT_S 초 뒤(또는 👍·버튼) 결제 완료로 넘어감
const PAY_WAIT_S = 10;
let payTimer = null;
let payTick = null;
let payLeft = PAY_WAIT_S;
const placeName = () => t({ takeout: "place_takeout", delivery: "place_delivery" }[state.place] || "place_dine");

// 결제 화면 글자 (QR 내용도 지금 언어로)
function renderPayText() {
  const total = won(cartTotal());
  const text = t("qr_text", { no: state.orderNo + 1, place: placeName(), count: cartCount(), total });
  if (LOCAL_AI) setLocalQr(text);   // 서버 없음 → 브라우저에서 QR 그리기
  else $("pay-qr").src = "/api/qr?text=" + encodeURIComponent(text);
  $("pay-total").textContent = total;
  $("pay-wait").innerHTML = t("pay_wait", { n: payLeft });
}

function startPay() {
  if (!state.cart.length) return toast(t("toast_no_item"));
  clearTimeout(payTimer); clearInterval(payTick);
  payLeft = PAY_WAIT_S;
  renderPayText();
  show("pay");
  payTick = setInterval(() => { payLeft = Math.max(0, payLeft - 1); $("pay-left").textContent = payLeft; }, 1000);
  payTimer = setTimeout(finishOrder, PAY_WAIT_S * 1000);
}

function finishOrder() {
  clearTimeout(payTimer); clearInterval(payTick);
  state.orderNo++;
  // 결제 완료 → 완료 화면 문구용으로 주문 내용만 남기고 장바구니는 비움
  state.lastOrder = { count: cartCount(), total: cartTotal() };
  state.cart = [];
  renderCartPanel();
  $("done-no").textContent = state.orderNo;
  renderDoneText();
  show("done");
  payTimer = setTimeout(() => { if (state.screen === "done") goStart(); }, 8000);
}

function renderDoneText() {
  const o = state.lastOrder || { count: 0, total: 0 };
  $("done-sum").textContent = t("done_sum", { place: placeName(), count: o.count, total: won(o.total) });
}

// 언어 바꾸기 → 고정 글자 + 지금 보이는 화면을 다시 그림
function setLang(lang) {
  if (!LANGS.includes(lang)) return;
  LANG = lang;
  renderLangText();
  if (state.cat) renderGrid();
  renderCartPanel();
  if (state.screen === "confirm") renderConfirm();
  if (state.screen === "pay") renderPayText();
  if (state.screen === "done") renderDoneText();
  if (state.sheet) renderSheet();
  setStatus(lastStatus);
}

/* ------------------------------------------------------------ 명령 */
const commands = {
  place(el) {
    state.place = el ? el.dataset.place : "dine";
    // 담아 둔 메뉴가 있으면 새 주문 방식 가격으로 다시 계산 (배달 ↔ 매장)
    state.cart.forEach((c) => { c.price = linePrice(c); });
    toast(t("toast_place", { place: placeName() }));
    goMenu();
  },
  lang(el) { setLang(el.dataset.lang); toast(t("toast_lang")); },
  "lang-next"() { setLang(LANGS[(LANGS.indexOf(LANG) + 1) % LANGS.length]); toast(t("toast_lang")); },
  "open-cat"(el) { if (state.screen !== "menu") show("menu"); openCategory(el.dataset.id); },
  "open-item"(el) { openItem(Number(el.dataset.index)); },
  opt(el) { if (state.sheet) { state.sheet.option = el.dataset.value; renderSheet(); } },
  bun(el) { if (state.sheet) { state.sheet.bun = el.dataset.value; renderSheet(); } },
  set_dessert(el) { if (state.sheet) { state.sheet.dessert = el.dataset.value; renderSheet(); } },
  set_drink(el) { if (state.sheet) { state.sheet.drink = el.dataset.value; renderSheet(); } },
  "opt-page"(el) {
    if (!state.sheet) return;
    const g = el.dataset.grp, n = Math.ceil((OPT()[g] || []).length / OPT_PER_PAGE);
    state.sheet.page[g] = Math.max(0, Math.min(n - 1, (state.sheet.page[g] || 0) + Number(el.dataset.dir)));
    renderSheet();
  },
  "top-inc"(el) {
    if (!state.sheet) return;
    const id = el.dataset.id, cur = state.sheet.toppings[id] || 0;
    state.sheet.toppings[id] = Math.min(3, cur + 1);   // 한 토핑 최대 3개
    renderSheet();
  },
  "top-dec"(el) {
    if (!state.sheet) return;
    const id = el.dataset.id;
    state.sheet.toppings[id] = Math.max(0, (state.sheet.toppings[id] || 0) - 1);
    renderSheet();
  },
  add() {
    if (!state.sheet) return;
    const sel = state.sheet;
    closeSheet();
    if (sel.item.price) addToCart(sel);
  },
  "close-sheet"() { closeSheet(); },
  inc(el) { changeQty(el.dataset.key, +1); },
  dec(el) { changeQty(el.dataset.key, -1); },
  "clear-cart"() { state.cart = []; renderCartPanel(); toast(t("toast_cleared")); },
  checkout() {
    if (!state.cart.length) return toast(t("toast_need_item"));
    closeSheet();
    renderConfirm(); show("confirm");
  },
  pay() { startPay(); },
  finish() { finishOrder(); },
  more() { show("menu"); },
  next() {
    if (state.screen !== "menu" || state.sheet) return;
    if (state.page < pageCount() - 1) { state.page++; return renderGrid("next"); }
    const cats = state.content.categories, i = cats.indexOf(state.cat);
    openCategory(cats[(i + 1) % cats.length].id, "next");
  },
  prev() {
    if (state.screen !== "menu" || state.sheet) return;
    if (state.page > 0) { state.page--; return renderGrid("prev"); }
    const cats = state.content.categories, i = cats.indexOf(state.cat);
    openCategory(cats[(i - 1 + cats.length) % cats.length].id, "prev");
  },
  staff() { toast(t("toast_staff")); },
  // 👍 = 지금 화면의 '기본 동작'
  confirm() {
    if (state.sheet) return commands.add();
    if (state.screen === "start") return commands.place(null);
    if (state.screen === "menu") return commands.checkout();
    if (state.screen === "confirm") return startPay();
    if (state.screen === "pay") return finishOrder();
    if (state.screen === "done") return goStart();
  },
  // 👎 = 한 단계 뒤로
  back() {
    if (state.sheet) return closeSheet();
    if (state.screen === "menu") return goStart(true);
    if (state.screen === "confirm") return show("menu");
    if (state.screen === "pay") { clearTimeout(payTimer); clearInterval(payTick); return show("confirm"); }
    if (state.screen === "done") return goStart();
  },
  // ✌️ = 처음으로 (주문 취소)
  home() {
    if (state.screen === "done") return goStart();   // 주문이 끝났으면 다음 손님처럼 처음부터
    if (state.screen !== "start") { goStart(true); toast(t("toast_home")); }
  },
};

function run(action, el, label) {
  const fn = commands[action];
  if (!fn) return;
  state.lastInput = Date.now();
  if (label) toast(label);
  fn(el);
}

/* ------------------------------------------------------------ 커서 · 클릭 */
/* 커서를 부드럽게 — 세 단계
 * 1) 튐 확인: 직전보다 화면의 8% 넘게 한 번에 바뀐 좌표는 바로 쓰지 않고, 다음 좌표가 그 근처면 그때 인정
 *    (한 장면만 박스가 엉뚱하게 잡힌 값은 버려짐, 평소 움직임은 늦어지지 않음)
 * 2) One Euro 필터 (서버에서 손 좌표가 올 때마다, 초당 약 20번)
 *    손이 느리면 강하게 다듬어 떨림 제거, 빠르면 약하게 다듬어 늦지 않게 (속도에 따라 다듬는 정도가 바뀜)
 *    Casiez et al., "1€ Filter" (CHI 2012) — 마우스·VR 컨트롤러 떨림 보정에 널리 쓰는 방법
 * 3) 일정한 속도로 잇기: 좌표는 초당 약 20번만 오므로, 지금 위치에서 새 좌표까지를
 *    '좌표가 오는 간격' 동안 같은 속도로 이동 → 덜컥거리지 않고 미끄러지듯 (대신 약 1장면 늦음)
 */
const EURO = { minCutoff: 0.6, beta: 3.0, dCutoff: 1.0 };  // minCutoff↓ = 멈췄을 때 더 안정, beta↑ = 빠를 때 더 즉각
const JUMP = 0.08;        // 한 번에 이보다 크게 바뀌면 다음 좌표로 확인 (화면 비율)
const cursorPos = { x: 0.5, y: 0.5 };
const seg = { fx: 0.5, fy: 0.5, tx: 0.5, ty: 0.5, t0: 0, dur: 50 };   // 지금 이동 중인 구간
let lastRawAt = 0;
let updateGap = 50;       // 좌표가 오는 평균 간격(ms), 자동 측정

function lowpassAlpha(cutoff, dt) {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
}

class OneEuro {
  constructor() { this.reset(); }
  reset() { this.x = null; this.dx = 0; this.t = 0; }
  filter(v, t) {
    if (this.x === null) { this.x = v; this.t = t; return v; }
    const dt = Math.max(1e-3, t - this.t);
    this.t = t;
    const rawDx = (v - this.x) / dt;                                   // 속도 (화면 비율/초)
    this.dx += lowpassAlpha(EURO.dCutoff, dt) * (rawDx - this.dx);       // 속도도 살짝 다듬기
    const cutoff = EURO.minCutoff + EURO.beta * Math.abs(this.dx);       // 빠를수록 cutoff↑ = 덜 다듬음
    this.x += lowpassAlpha(cutoff, dt) * (v - this.x);
    return this.x;
  }
}

// 튐 확인: 크게 바뀐 좌표는 '보류'했다가 다음 좌표가 그 근처일 때만 인정
const gate = { last: null, pending: null };
function spikeGate(p) {
  if (!gate.last) { gate.last = p; return p; }
  const far = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) > JUMP;
  if (!far(p, gate.last)) { gate.pending = null; gate.last = p; return p; }
  if (gate.pending && !far(p, gate.pending)) { gate.pending = null; gate.last = p; return p; }  // 두 번 연속 → 진짜 이동
  gate.pending = p;          // 처음 본 큰 변화는 보류 (한 장면짜리 튐이면 다음에 버려짐)
  return null;
}

const euroX = new OneEuro();
const euroY = new OneEuro();

function resetCursorFilter(x, y) {
  euroX.reset(); euroY.reset();
  gate.last = [x, y]; gate.pending = null;
  cursorPos.x = seg.fx = seg.tx = x;
  cursorPos.y = seg.fy = seg.ty = y;
}

// 새 목표점: 지금 보이는 위치에서 목표까지를 '좌표 간격' 동안 일정한 속도로
function glideTo(x, y, dur) {
  seg.fx = cursorPos.x; seg.fy = cursorPos.y;
  seg.tx = x; seg.ty = y;
  seg.t0 = performance.now();
  seg.dur = dur;
}

// 손 커서 좌표(0~1)는 화면 전체가 아니라 '세로 키오스크 틀' 안에 대응 → 카메라 패널 쪽으로 새지 않음
function frameRect() { return $("kiosk").getBoundingClientRect(); }

function placeCursor(nx, ny) {
  const c = $("cursor");
  state.cursor = { x: nx, y: ny, visible: true };
  const r = frameRect();
  const px = r.left + nx * r.width;
  const py = r.top + ny * r.height;
  c.style.left = px + "px";
  c.style.top = py + "px";
  c.classList.add("show");
  updateHover(px, py);
}

// source: "hand" = 손(튐 확인 + 필터 + 일정 속도로 잇기), "mouse" = 마우스(바로 이동)
function moveCursor(nx, ny, source = "hand") {
  const wasHidden = !state.cursor.visible;
  const now = performance.now();
  if (source === "mouse" || wasHidden) {  // 처음 나타날 때는 그 자리에 바로
    resetCursorFilter(nx, ny);
    if (source === "hand") { euroX.filter(nx, now / 1000); euroY.filter(ny, now / 1000); }
    placeCursor(nx, ny);
  } else {
    if (lastRawAt) updateGap = 0.8 * updateGap + 0.2 * Math.min(150, Math.max(20, now - lastRawAt));
    const p = spikeGate([nx, ny]);
    if (p) glideTo(euroX.filter(p[0], now / 1000), euroY.filter(p[1], now / 1000), updateGap);
  }
  lastRawAt = now;
  state.lastInput = Date.now();
}

function cursorTick(now) {
  if (state.cursor.visible) {
    const k = Math.min(1, (now - seg.t0) / seg.dur);
    const x = seg.fx + (seg.tx - seg.fx) * k;
    const y = seg.fy + (seg.ty - seg.fy) * k;
    if (Math.abs(x - cursorPos.x) > 0.0002 || Math.abs(y - cursorPos.y) > 0.0002) {
      cursorPos.x = x; cursorPos.y = y;
      placeCursor(x, y);
    }
  }
  requestAnimationFrame(cursorTick);
}

function targetAt(px, py) {
  const el = document.elementFromPoint(px, py);
  return el ? el.closest(".target") : null;
}

function updateHover(px, py) {
  const t = targetAt(px, py);
  if (t !== state.hoverEl) {
    if (state.hoverEl) state.hoverEl.classList.remove("hover");
    state.hoverEl = t;
    state.hoverSince = performance.now();
    if (t) t.classList.add("hover");
  }
}

// 화면 좌표(px)에 있는 버튼 누르기 — 서버 클릭은 '손을 쥐기 직전 위치'라 커서가 도착하기 전에 바로 판정
function clickTargetAt(px, py) {
  const at = (x, y) => ($("kiosk").contains(document.elementFromPoint(x, y)) ? targetAt(x, y) : null);
  let c = at(px, py);
  // 작은 버튼(◀ ▶, + −) 바로 옆을 눌렀으면 가장 가까운 버튼으로 (손 좌표는 몇 % 정도 어긋날 수 있음)
  if (!c) {
    const r = frameRect().width * 0.03;
    for (const [dx, dy] of [[r, 0], [-r, 0], [0, r], [0, -r], [r, r], [-r, r], [r, -r], [-r, -r]]) {
      c = at(px + dx, py + dy);
      if (c) break;
    }
  }
  // 그래도 없으면 방금까지 노랗게 표시되던(가리키던) 버튼
  if (!c && state.hoverEl && document.body.contains(state.hoverEl)) c = state.hoverEl;
  pressTarget(c);
}

function clickAtCursor(source) {
  pressTarget(state.hoverEl);
}

function pressTarget(el) {
  const c = $("cursor");
  c.classList.add("click");
  setTimeout(() => c.classList.remove("click"), 150);
  if (!el) return;
  el.classList.add("pressed");
  setTimeout(() => el.classList.remove("pressed"), 150);
  state.hoverSince = performance.now() + 99999; // 클릭 직후 dwell 재발동 방지
  run(el.dataset.action, el);
}

// dwell(가만히 가리키기) 진행 링
function dwellTick() {
  const ring = $("dwell-ring");
  const full = 163.4;
  if (DWELL_CLICK && state.hoverEl && state.cursor.visible) {
    const p = Math.min(1, (performance.now() - state.hoverSince) / DWELL_MS);
    ring.style.strokeDashoffset = full * (1 - Math.max(0, p));
    if (p >= 1) clickAtCursor("dwell");
  } else {
    ring.style.strokeDashoffset = full;
  }
  // 상단 남은 시간 (실제 키오스크처럼) — 0 이 되면 주문을 비우고 처음 화면으로 (다음 손님)
  const left = Math.max(0, Math.ceil((IDLE_MS - (Date.now() - state.lastInput)) / 1000));
  $("timer").textContent = `${String(Math.floor(left / 60)).padStart(2, "0")}:${String(left % 60).padStart(2, "0")}`;
  if (left === 0 && state.screen !== "start") goStart();
  requestAnimationFrame(dwellTick);
}

/* ------------------------------------------------------------ 표시 요소 */
let toastTimer = null;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 1100);
}

const HOLD_ICON = { like: "👍", dislike: "👎", peace: "✌️" };
let holdTimer = null;
function showHold(gesture, progress) {
  $("hold").classList.add("show");
  $("hold-icon").textContent = HOLD_ICON[gesture] || "✋";
  $("hold-fill").style.width = Math.round(progress * 100) + "%";
  clearTimeout(holdTimer);
  holdTimer = setTimeout(() => $("hold").classList.remove("show"), 300);
}

function highlightGuide(gesture) {
  document.querySelectorAll(".glist .g").forEach((g) => g.classList.toggle("on", g.dataset.g === gesture));
}

let lastStatus = undefined;   // 언어를 바꿀 때 상태 글자를 다시 쓰려고 보관
function setStatus(s) {
  lastStatus = s;
  if (s === undefined) return;
  const dot = $("status-dot");
  if (!s) { dot.className = "dot"; $("status-text").textContent = t("disconnected"); return; }
  if (s.error) { dot.className = "dot warn"; $("status-text").textContent = s.error; return; }
  dot.className = "dot " + (s.camera ? "on" : "warn");
  const where = s.local ? t("local_ai") : s.remote ? t(IS_MOBILE ? "phone_cam" : "pc_cam") : "";
  const backend = (s.backend || "").toUpperCase();
  $("status-text").textContent = s.camera ? `${where}${backend} · ${s.fps} FPS · ${s.latency_ms} ms`
    : (REMOTE ? t("tap_camera") : t("no_camera_mode"));
  $("preview-stats").textContent = s.camera ? t("stats", { fps: s.fps, hands: s.hands }) : t("off");
  $("cam-mode").textContent = s.pose ? t("mode_pose") : t("mode_box");
  $("cam-source").textContent = !s.hands ? "" : t(s.cursor_source === "finger" ? "src_finger" : "src_box");
  // 노트북 웹캠 영상은 서버(/video)에서, 폰은 자기 카메라(<video>)에서
  if (s.camera && !s.remote && !$("cam-view").classList.contains("laptop")) {
    $("cam-view").classList.add("laptop");
    $("preview-img").src = "/video";
  }
  if (s.boxes) setHands(s);
  if (s.gesture !== undefined) highlightGuide(s.gesture);
}

/* ------------------------------------------------------------ 카메라 창 손 효과
 * 서버가 보낸 손 박스(boxes)·관절점(kpts)을 카메라 영상 위 <canvas> 에 그림.
 * - 박스: 손동작 색으로 빛나는 둥근 테두리 + 이름표
 * - 관절점 21개(포즈 모델이 있을 때): 손가락 뼈대 선 + 마디 점, 손가락 끝은 크게
 * - 검지 끝(포인터): 반짝이 꼬리 → 커서가 어디서 나오는지 눈에 보이게
 * 카메라 영상은 거울처럼 뒤집어 보여 주므로 x 좌표도 1 - x 로 뒤집어 그림.
 */
const BOX_COLORS = { one: "#3ab4ff", fist: "#ff4d4f", palm: "#35d07f", like: "#ffc21a",
                     dislike: "#c86bff", peace: "#ff6bd6" };
// 카메라 창 이름표의 손동작 이름 (언어별, i18n.js 의 g_*)
const gestureName = (label) => (I18N.ko["g_" + label] ? t("g_" + label) : label);
const GESTURE_EMOJI = { one: "☝️", fist: "✊", palm: "✋", like: "👍", dislike: "👎", peace: "✌️" };
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10],
  [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const FINGERTIPS = [4, 8, 12, 16, 20];
const hands = { boxes: [], kpts: [], active: null, at: 0, particles: [] };

// 지금 조작 중인 손인지: 서버가 알려 준 active 박스와 거의 같은 박스 (여러 사람 손이 보일 때 구분)
function boxIoU(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return u > 0 ? inter / u : 0;
}
const isActiveBox = (b) => !hands.active || boxIoU(b.slice(2, 6), hands.active) > 0.5;
// 관절점 묶음이 조작 중인 손 안에 있는지 (손목·손가락 점의 가운데로 판단)
function isActiveKpts(k) {
  if (!hands.active) return true;
  const pts = k.filter((p) => p[2] >= 0.35);
  if (!pts.length) return false;
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length, cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  const [x1, y1, x2, y2] = hands.active;
  return cx >= x1 && cx <= x2 && cy >= y1 && cy <= y2;
}

function setHands(s) {
  hands.boxes = s.boxes || [];
  hands.kpts = s.kpts || [];
  hands.active = s.active || null;
  hands.at = performance.now();
  updateNow(s);
}

// '지금 인식' 카드: 가장 큰 손의 동작 이름·확신도
function updateNow(s) {
  const now = $("now");
  // 조작 중인 손 (없으면 가장 큰 손)
  const big = hands.boxes.find((b) => hands.active && isActiveBox(b))
    || hands.boxes.slice().sort((a, b) => (b[4] - b[2]) * (b[5] - b[3]) - (a[4] - a[2]) * (a[5] - a[3]))[0];
  if (!big) {
    now.classList.remove("active");
    $("now-emoji").textContent = "✋";
    $("now-name").textContent = t("raise_hand");
    $("now-fill").style.width = "0%";
    return;
  }
  const [label, conf] = big;
  const color = BOX_COLORS[label] || "#ffffff";
  now.classList.add("active");
  now.style.setProperty("--now-color", color);
  $("now-emoji").textContent = GESTURE_EMOJI[label] || "🖐️";
  $("now-name").textContent = gestureName(label);
  $("now-fill").style.width = Math.round(conf * 100) + "%";
}

function mediaEl() {
  const view = $("cam-view");
  if (view.classList.contains("phone")) return $("preview-cam");
  if (view.classList.contains("laptop")) return $("preview-img");
  return null;
}

function overlayTick() {
  requestAnimationFrame(overlayTick);
  const c = $("preview-boxes"), m = mediaEl();
  if (!m || !m.clientWidth) return;
  if (c.width !== m.clientWidth || c.height !== m.clientHeight) {
    c.width = m.clientWidth; c.height = m.clientHeight;
  }
  const W = c.width, H = c.height, g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  const age = performance.now() - hands.at;
  const alpha = age < 250 ? 1 : Math.max(0, 1 - (age - 250) / 400);  // 손이 사라지면 서서히
  const X = (x) => (1 - x) * W, Y = (y) => y * H;                      // 거울 반전 좌표

  g.save();
  g.globalAlpha = alpha;
  for (const b of hands.boxes) {
    const [label, conf, x1, y1, x2, y2] = b;
    const left = X(x2), top = Y(y1), bw = (x2 - x1) * W, bh = (y2 - y1) * H;
    if (!isActiveBox(b)) {
      // 다른 사람 손: 회색 점선 + '무시' (커서·명령에 쓰지 않음)
      g.setLineDash([6, 5]); g.strokeStyle = "rgba(170,170,170,0.8)"; g.lineWidth = 2;
      g.beginPath(); g.roundRect(left, top, bw, bh, 10); g.stroke(); g.setLineDash([]);
      g.font = "bold 12px sans-serif"; g.fillStyle = "rgba(60,60,60,0.85)";
      g.beginPath(); g.roundRect(left, Math.max(2, top - 20), 44, 18, 9); g.fill();
      g.fillStyle = "#ddd"; g.fillText(t("ignored"), left + 9, Math.max(2, top - 20) + 13);
      continue;
    }
    const color = BOX_COLORS[label] || "#ffffff";
    // 손 주변 은은한 빛
    const glow = g.createRadialGradient(left + bw / 2, top + bh / 2, 0, left + bw / 2, top + bh / 2, Math.max(bw, bh) * 0.8);
    glow.addColorStop(0, color + "55"); glow.addColorStop(1, color + "00");
    g.fillStyle = glow;
    g.fillRect(left - bw * 0.3, top - bh * 0.3, bw * 1.6, bh * 1.6);
    // 빛나는 둥근 테두리
    g.shadowColor = color; g.shadowBlur = 16;
    g.strokeStyle = color; g.lineWidth = 3;
    g.beginPath(); g.roundRect(left, top, bw, bh, 14); g.stroke();
    g.shadowBlur = 0;
    // 이름표
    const text = `${GESTURE_EMOJI[label] || ""} ${gestureName(label)} ${Math.round(conf * 100)}%`;
    g.font = "bold 14px sans-serif";
    const tw = g.measureText(text).width + 16, ty = Math.max(2, top - 26);
    g.fillStyle = color;
    g.beginPath(); g.roundRect(left, ty, tw, 22, 11); g.fill();
    g.fillStyle = "#111"; g.fillText(text, left + 8, ty + 16);
  }
  // 손가락 관절 (포즈 모델이 있을 때)
  for (const k of hands.kpts) {
    if (!isActiveKpts(k)) continue;           // 다른 사람 손가락 점은 그리지 않음
    const ok = (i) => k[i] && k[i][2] >= 0.35;
    g.lineCap = "round";
    g.shadowColor = "#ffffff"; g.shadowBlur = 8;
    g.strokeStyle = "rgba(255,255,255,0.85)"; g.lineWidth = 3;
    for (const [a, b] of HAND_EDGES) {
      if (!ok(a) || !ok(b)) continue;
      g.beginPath(); g.moveTo(X(k[a][0]), Y(k[a][1])); g.lineTo(X(k[b][0]), Y(k[b][1])); g.stroke();
    }
    k.forEach(([x, y, cf], i) => {
      if (cf < 0.35) return;
      const tip = FINGERTIPS.includes(i);
      g.shadowColor = i === 8 ? "#ffc21a" : "#ff6b8a"; g.shadowBlur = tip ? 14 : 6;
      g.fillStyle = i === 8 ? "#ffc21a" : (tip ? "#ffd1dc" : "#ffffff");
      g.beginPath(); g.arc(X(x), Y(y), i === 8 ? 7 : (tip ? 5 : 3.5), 0, Math.PI * 2); g.fill();
    });
  }
  g.restore();

  // 검지 끝(없으면 '가리키기' 박스 위쪽)에서 반짝이 꼬리
  const tip = pointerTip();
  if (tip && alpha > 0.5) {
    for (let i = 0; i < 2; i++) {
      hands.particles.push({ x: X(tip[0]), y: Y(tip[1]), vx: (Math.random() - 0.5) * 1.6,
        vy: (Math.random() - 0.5) * 1.6 - 0.4, life: 1, r: 2 + Math.random() * 3 });
    }
  }
  g.save();
  hands.particles = hands.particles.filter((p) => (p.life -= 0.035) > 0);
  for (const p of hands.particles) {
    p.x += p.vx; p.y += p.vy;
    g.globalAlpha = p.life;
    g.shadowColor = "#ffc21a"; g.shadowBlur = 10;
    g.fillStyle = p.life > 0.6 ? "#fff6c2" : "#ffc21a";
    g.beginPath(); g.arc(p.x, p.y, p.r * p.life, 0, Math.PI * 2); g.fill();
  }
  g.restore();
}

// 커서를 움직이는 지점: 포즈가 있으면 검지 끝, 없으면 '가리키기' 손 박스 위쪽 20%
function pointerTip() {
  const pointer = hands.boxes.find((b) => b[0] === "one" && isActiveBox(b));
  if (!pointer) return null;
  for (const k of hands.kpts) {
    const t = k[8];
    if (t && t[2] >= 0.5 && t[0] >= pointer[2] && t[0] <= pointer[4] && t[1] >= pointer[3] && t[1] <= pointer[5]) {
      return [t[0], t[1]];
    }
  }
  return [(pointer[2] + pointer[4]) / 2, pointer[3] + 0.2 * (pointer[5] - pointer[3])];
}

/* ------------------------------------------------------------ 서버 이벤트 */
function handleEvent(e) {
  switch (e.type) {
    case "status": setStatus(e); break;
    case "cursor": moveCursor(e.x, e.y); highlightGuide(e.gesture); break;
    case "click":
      highlightGuide("fist");
      if (e.x !== undefined && e.y !== undefined) {
        // 클릭은 손을 쥐기 직전 위치 → 그 자리 버튼을 누르고, 커서는 순간이동 대신 0.15초 동안 미끄러져 돌아감
        const r = frameRect();
        clickTargetAt(r.left + e.x * r.width, r.top + e.y * r.height);
        euroX.reset(); euroY.reset(); gate.last = [e.x, e.y]; gate.pending = null;
        glideTo(e.x, e.y, 150);
        break;
      }
      clickAtCursor("fist");
      break;
    case "swipe":
      highlightGuide("palm");
      // 손을 왼쪽으로 쓸면 다음 페이지 (스마트폰과 같은 방향)
      if (e.direction === "left") run("next", null, t("swipe_next"));
      else run("prev", null, t("swipe_prev"));
      break;
    case "hold": showHold(e.gesture, e.progress); highlightGuide(e.gesture); break;
    case "confirm": highlightGuide("like"); run("confirm", null, t("cmd_confirm")); break;
    case "back": highlightGuide("dislike"); run("back", null, t("cmd_back")); break;
    case "home": highlightGuide("peace"); run("home", null); break;
    case "hand_lost":
      $("cursor").classList.remove("show");
      state.cursor.visible = false;
      if (state.hoverEl) state.hoverEl.classList.remove("hover");
      state.hoverEl = null;
      highlightGuide(null);
      break;
  }
}

const WS_BASE = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}`;

function connect() {
  const ws = new WebSocket(`${WS_BASE}/ws`);
  ws.onmessage = (m) => handleEvent(JSON.parse(m.data));
  ws.onclose = () => { setStatus(null); setTimeout(connect, 1500); };
  window._ws = ws;
}

/* ------------------------------------------------------------ 폰 카메라 모드
 * 링크(https://xxxx.trycloudflare.com)로 다른 기기에서 열면 그 기기의 카메라를 씀.
 * 폰 → 서버: 카메라 사진(JPEG) 1장 / 서버 → 폰: 이벤트들 + status
 * status 를 받으면 다음 사진을 보냄 → 서버가 느려도 사진이 밀려 쌓이지 않음.
 * 강제로 켜기/끄기: 주소 뒤에 ?cam=1 / ?cam=0
 */
const LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]"];
const PARAMS = new URLSearchParams(location.search);
const camParam = PARAMS.get("cam");
// 서버 없는 웹 버전 (GitHub Pages): 모델을 이 브라우저에서 직접 실행 (web/local_ai.js). 강제: ?ai=local
const LOCAL_AI = PARAMS.get("ai") === "local" || location.hostname.endsWith("github.io");
const REMOTE = LOCAL_AI || (camParam !== null ? camParam === "1" : !LOCAL_HOSTS.includes(location.hostname));
// 휴대폰인지 컴퓨터인지 (안내 문구·카메라 설정이 다름). 카카오톡 등 앱 안 브라우저인지
const UA = navigator.userAgent || "";
const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(UA);
const IN_KAKAO = /KAKAOTALK/i.test(UA);
const CAM_WIDTH = 640;          // 보내는 사진 가로 크기 (모델 입력 640 과 같게, 작으면 손이 작아져 인식↓)
const CAM_MIN_GAP_MS = 90;      // 최대 약 11장/초
const cam = { ws: null, video: null, canvas: null, lastSent: 0, waiting: false };

function setupRemoteMode() {
  // 폰 세로 화면에서도 키오스크 배치가 깨지지 않게 넓은 화면으로 보고 축소
  if (Math.min(screen.width, screen.height) < 900) {
    document.querySelector('meta[name="viewport"]').content = "width=1280";
  }
  if (!IS_MOBILE) {  // 컴퓨터로 열면 '휴대폰' 대신 '웹캠' 안내 (언어를 바꿔도 유지되게 키를 바꿈)
    $("cs-title").dataset.i18n = "cs_title_pc";
    $("cs-body").dataset.i18nHtml = "cs_body_pc";
    applyStaticText();
  }
  if (IN_KAKAO) $("cam-kakao").classList.add("show");
  $("cam-start").classList.add("show");
  $("cam-start-btn").addEventListener("click", startPhoneCamera);
  $("cam-mouse-btn").addEventListener("click", () => {   // 카메라 없이 마우스·키보드로 둘러보기
    $("cam-start").classList.remove("show");
  });
  $("cam-open-ext").addEventListener("click", openExternal);
  $("cam-copy").addEventListener("click", copyLink);
}

// 카카오톡 안 브라우저 → 기기의 기본 브라우저로 열기 (카카오톡이 지원하는 주소 형식)
function openExternal() {
  location.href = `kakaotalk://web/openExternal?url=${encodeURIComponent(location.href)}`;
  setTimeout(copyLink, 800);   // 안 열리는 환경(일부 PC 버전 등)이면 링크라도 복사
}

async function copyLink() {
  try {
    await navigator.clipboard.writeText(location.href);
  } catch (err) {   // 클립보드 권한이 없으면 예전 방식
    const ta = document.createElement("textarea");
    ta.value = location.href;
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (e) { /* 무시 */ }
    ta.remove();
  }
  $("cam-start-msg").textContent = t("cs_copied");
}

async function startPhoneCamera() {
  const msg = $("cam-start-msg");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    msg.textContent = t("cs_no_support");
    return;
  }
  try {
    // 휴대폰은 앞 카메라, 컴퓨터는 기본 웹캠 (facingMode 를 모르는 웹캠 드라이버가 있어 컴퓨터에선 빼기)
    const video = IS_MOBILE
      ? { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }
      : { width: { ideal: 640 }, height: { ideal: 480 } };
    const stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    cam.video = $("preview-cam");
    cam.video.srcObject = stream;
    await cam.video.play();
  } catch (err) {
    // 원인별 안내: 카메라 없음 / 다른 프로그램이 사용 중 / 권한 거부(카카오톡 안이면 다른 브라우저 안내)
    const name = (err && err.name) || "";
    if (name === "NotFoundError" || name === "OverconstrainedError") msg.textContent = t("cs_no_camera");
    else if (name === "NotReadableError" || name === "AbortError") msg.textContent = t("cs_busy");
    else msg.textContent = t("cs_denied");
    if (IN_KAKAO) $("cam-kakao").classList.add("show");
    return;
  }
  cam.canvas = document.createElement("canvas");
  $("cam-start").classList.remove("show");
  $("cam-view").classList.add("phone");
  if (LOCAL_AI) startLocalAI();
  else connectCam();
}

/* ------------------------------------------------------------ 웹 버전 (서버 없이 브라우저에서 YOLO)
 * 카메라 → web/local_ai.js (ONNX Runtime Web 으로 YOLO) → web/gestures.js (Python 과 같은 규칙) → handleEvent
 * 서버 방식과 같은 이벤트·status 를 만들어 화면 코드는 그대로 씀 */
const local = { ai: null, gi: null, fps: 0, prev: 0 };

async function startLocalAI() {
  const msg = $("cam-start-msg");
  try {
    if (!local.ai) {
      $("cam-start").classList.add("show");          // 모델을 받는 동안 안내 유지
      msg.textContent = t("ai_loading");
      const cfg = await (await fetch("config.json")).json();
      local.ai = new LocalAIKit.LocalAI(cfg);
      await local.ai.init();
      local.gi = new Gestures.GestureInterpreter(cfg.gesture);
    }
  } catch (err) {
    console.error(err);
    msg.textContent = t("ai_fail");
    return;
  }
  $("cam-start").classList.remove("show");
  localLoop();
}

async function localLoop() {
  const v = cam.video;
  if (v && v.videoWidth && !document.hidden) {
    let res;
    try {
      res = await local.ai.detect(v, local.gi.activeBox);
    } catch (err) {
      // GPU 실행 오류 → CPU 로 바꿔 계속 (예전에는 여기서 반복이 멈춰 화면이 그대로 멈춘 것처럼 보였음)
      console.error("[브라우저 AI] 인식 오류", err);
      const switched = await local.ai.fallbackToCpu().catch(() => false);
      if (!switched) setStatus({ error: "AI 오류 — 새로고침하거나 주소 끝에 ?cpu 를 붙여 주세요" });
      setTimeout(() => requestAnimationFrame(localLoop), switched ? 0 : 1000);
      return;
    }
    const { dets, poses, ms } = res;
    local.ai.lastMs = ms;
    const now = performance.now() / 1000;
    if (local.prev) {
      const dt = now - local.prev;
      local.fps = local.fps ? 0.8 * local.fps + 0.2 / dt : 1 / dt;
    }
    local.prev = now;
    const gi = local.gi;
    gi.update(dets, now, poses).forEach(handleEvent);
    handleEvent({
      type: "status", backend: `yolo · ${local.ai.backend}`, camera: true, remote: true, local: true,
      fps: Math.round(local.fps * 10) / 10, latency_ms: Math.round(ms), hands: dets.length,
      gesture: gi.stableGesture, pose: !!local.ai.pose, cursor_source: gi.cursorSource,
      ...Gestures.overlay(dets, poses, gi.activeBox),
    });
  }
  // 다음 사진: 인식이 오래 걸린 기기는 화면(커서·버튼)이 먼저 그려지도록 잠깐 쉬었다가
  const last = local.ai ? local.ai.lastMs || 0 : 0;
  if (last > 60) setTimeout(() => requestAnimationFrame(localLoop), 30);
  else requestAnimationFrame(localLoop);
}

// QR (데모): 서버의 /api/qr 대신 브라우저에서 그림
let qrLoading = null;
async function setLocalQr(text) {
  if (!window.qrcode) {
    qrLoading = qrLoading || new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "https://cdn.jsdelivr.net/npm/qrcode-generator@2.0.4/dist/qrcode.js";
      s.onload = resolve; s.onerror = reject;
      document.head.appendChild(s);
    });
    try { await qrLoading; } catch (e) { return; }
    window.qrcode.stringToBytes = (s) => Array.from(new TextEncoder().encode(s));  // 한글(UTF-8)
  }
  const qr = window.qrcode(0, "M");
  qr.addData(text.slice(0, 300) || "수업용 데모");
  qr.make();
  $("pay-qr").src = qr.createDataURL(8, 2);
}

function connectCam() {
  const ws = new WebSocket(`${WS_BASE}/ws/cam`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { cam.waiting = false; sendFrame(); };
  ws.onmessage = (m) => {
    const e = JSON.parse(m.data);
    handleEvent(e);
    if (e.type === "status") {  // 이 사진 처리 끝 → 다음 사진
      cam.waiting = false;
      if (!e.error) setTimeout(sendFrame, Math.max(0, CAM_MIN_GAP_MS - (performance.now() - cam.lastSent)));
    }
  };
  ws.onclose = () => { setStatus(null); setTimeout(connectCam, 1500); };
  cam.ws = ws;
}

function sendFrame() {
  const v = cam.video;
  if (!cam.ws || cam.ws.readyState !== WebSocket.OPEN || cam.waiting) return;
  if (!v || !v.videoWidth) { setTimeout(sendFrame, 200); return; }
  const w = CAM_WIDTH, h = Math.round(v.videoHeight * CAM_WIDTH / v.videoWidth);
  cam.canvas.width = w; cam.canvas.height = h;
  cam.canvas.getContext("2d").drawImage(v, 0, 0, w, h);
  cam.waiting = true;
  cam.lastSent = performance.now();
  cam.canvas.toBlob((blob) => {
    if (blob && cam.ws.readyState === WebSocket.OPEN) cam.ws.send(blob);
    else cam.waiting = false;
  }, "image/jpeg", 0.8);
}

/* ------------------------------------------------------------ 마우스·키보드 (mock) */
window.addEventListener("mousemove", (ev) => {
  const r = frameRect();
  moveCursor((ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height, "mouse");
});
window.addEventListener("mousedown", () => clickAtCursor("mouse"));
window.addEventListener("keydown", (ev) => {
  const map = {
    ArrowLeft: () => handleEvent({ type: "swipe", direction: "right" }),
    ArrowRight: () => handleEvent({ type: "swipe", direction: "left" }),
    Enter: () => handleEvent({ type: "confirm" }),
    Backspace: () => handleEvent({ type: "back" }),
    h: () => handleEvent({ type: "home" }),
    p: () => togglePreview(),
  };
  const fn = map[ev.key] || map[ev.key.toLowerCase()];
  if (fn) { ev.preventDefault(); fn(); }
});

function togglePreview() {
  $("preview").classList.toggle("hidden");
}

/* ------------------------------------------------------------ 시작 */
loadContent().then(() => {
  requestAnimationFrame(dwellTick);
  requestAnimationFrame(cursorTick);
  requestAnimationFrame(overlayTick);
  show("start");
  if (REMOTE) {  // 다른 기기: 노트북 웹캠 이벤트(/ws) 대신 내 카메라(/ws/cam)
    setupRemoteMode();
    setStatus({ camera: false });
    return;
  }
  connect();
  fetch("/api/status").then((r) => r.json()).then(setStatus);
});
