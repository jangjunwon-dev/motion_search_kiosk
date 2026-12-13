/* 화면 글자 번역 (한국어 · English · 日本語)
 *
 * - 화면 틀(index.html)의 고정 글자: data-i18n="키" (글자만) / data-i18n-html="키" (<b>, <br> 포함)
 * - 코드에서 만드는 글자: t("키", {변수}) → "{n}개" 처럼 {이름} 자리에 값을 넣음
 * - 메뉴 이름·설명은 web/content/kiosk_content.json 의 i18n.en / i18n.ja (L() 함수가 고름)
 * - 처음 화면으로 돌아가면(다음 손님) 한국어로 되돌림
 */
"use strict";

const LANGS = ["ko", "en", "ja"];
const LANG_LABEL = { ko: "한국어", en: "English", ja: "日本語" };

const I18N = {
  ko: {
    page_title: "모션인식 비접촉 주문 키오스크",
    home: "⌂ 처음으로",
    demo_note: "수업용 데모 · 롯데리아와 무관",
    step_place: "주문방식선택", step_menu: "메뉴선택", step_confirm: "주문확인", step_pay: "결제하기", step_done: "결제완료",
    promo_sub: "TOUCH-FREE ORDER",
    choose_place: "주문 방식을 선택해 주세요",
    place_dine: "매장식사", place_takeout: "포장주문", place_delivery: "배달주문",
    combo: "콤보", bun_choice: "빵부터 맛있게", set_dessert: "세트 디저트", set_drink: "세트 음료", topping: "토핑",
    optional: "선택", change_ok: "변경 가능",
    place_hint: "☝️ 검지를 <b>위로 세워</b> 가리키고 ✊ 주먹을 쥐면 눌러져요<br>👍 엄지를 0.7초 유지하면 매장식사",
    order_count: "주문수", order_total: "총 주문금액",
    clear_cart: "전체취소", checkout: "결제",
    confirm_title: "주문 내역을 확인해 주세요", pay_total: "총 결제금액",
    add_more: "메뉴 추가", qr_pay: "QR 결제",
    qr_title: "휴대폰 카메라로 QR을 찍어 주세요", qr_alt: "결제 QR (데모)",
    pay_wait: "결제 기다리는 중 · <b id=\"pay-left\">{n}</b>초",
    pay_note: "수업용 데모예요 — QR에는 주문 정보 글자만 있고 실제 결제는 되지 않아요",
    pay_done_btn: "결제 완료 (데모)",
    done_title: "주문이 완료되었습니다", order_no: "주문번호", to_start: "처음으로",
    back: "이전", staff: "직원호출",
    sheet_title: "옵션을 선택해주세요", chosen: "선택 내역", sheet_total: "총 금액",
    cancel: "취소", add_to_order: "주문담기", ok: "확인",
    set_choice: "세트 선택", required: "필수 선택", quantity: "수량", basic: "기본",
    burger_only: "버거만", set: "세트", single: "단품", one_piece: "1개", info: "안내",
    fries: "포테이토", cola: "콜라",
    cart_empty: "🛍️ 아직 주문 내역을 담지 않으셨습니다.", cart_btn: "장바구니",
    confirm_empty: "담은 메뉴가 없어요 · 👎 로 메뉴 화면에 돌아가세요",
    toast_added: "🛒 {name} 담았어요", toast_place: "{place} 👋 메뉴를 골라 주세요",
    toast_cleared: "주문 내역을 비웠어요", toast_need_item: "메뉴를 먼저 담아 주세요",
    toast_no_item: "담은 메뉴가 없어요", toast_staff: "🔔 직원을 호출했어요 (데모)",
    toast_home: "처음 화면으로 돌아왔어요", toast_lang: "🌐 한국어",
    page_prev: "◀ 이전", page_next: "다음 ▶", swipe_next: "다음 메뉴 ▶", swipe_prev: "◀ 이전 메뉴", cmd_confirm: "👍 확인", cmd_back: "👎 뒤로",
    qr_text: "[수업용 데모 · 롯데리아와 무관] 주문번호 {no} · {place} · {count}개 · {total} · 실제 결제 아님",
    done_sum: "{place} · {count}개 · {total}",
    // 카메라 패널
    connecting: "연결 중…", disconnected: "서버 연결 끊김 — 재연결 중",
    phone_cam: "폰 카메라 · ", tap_camera: "📷 카메라 켜기를 눌러 주세요", no_camera_mode: "카메라 없음 · 마우스/키보드 모드",
    stats: "{fps} FPS · 손 {hands}", off: "꺼짐",
    mode_pose: "YOLO 손동작 + 손가락 관절", mode_box: "YOLO 손동작 인식",
    src_finger: "커서: 검지 끝", src_box: "커서: 손 위치",
    cam_none: "카메라 없음", cam_none_sub: "마우스·키보드로 조작", cam_alt: "카메라 영상",
    now_label: "지금 인식", raise_hand: "손을 들어 주세요", ignored: "무시",
    g_one: "가리키기", g_fist: "누르기", g_palm: "넘기기", g_like: "다음 단계", g_dislike: "이전", g_peace: "처음으로",
    gd_one: "검지를 위로 세워", gd_fist: "가리킨 뒤 주먹", gd_palm: "손 좌우로 흔들기",
    gd_hold: "0.7초 유지",
    // 폰 카메라 시작
    cs_title: "내 휴대폰 카메라로 주문해 보세요",
    cs_body: "앞 카메라에 손동작을 보여 주면 화면이 움직여요.<br>휴대폰을 세워 두고 <b>가로 화면</b>으로 쓰면 편해요.",
    cs_btn: "카메라 켜고 시작", cs_msg: "카메라 영상은 손동작 인식에만 쓰고 저장하지 않아요.",
    cs_no_support: "이 브라우저는 카메라를 지원하지 않아요. https 링크인지 확인하세요.",
    cs_denied: "카메라를 켤 수 없어요. 브라우저의 카메라 권한을 허용해 주세요.",
    cs_title_pc: "이 컴퓨터의 웹캠으로 주문해 보세요",
    cs_body_pc: "웹캠 앞에서 손동작을 보여 주면 화면이 움직여요.<br>카메라에서 <b>50cm~1m</b> 떨어져 손이 잘 보이게 해 주세요.",
    pc_cam: "웹캠 · ",
    local_ai: "브라우저 AI · ", ai_loading: "AI 모델을 받는 중이에요… (처음 한 번, 약 20MB)",
    ai_fail: "AI 모델을 불러오지 못했어요. 인터넷 연결을 확인하고 새로고침해 주세요.",
    cs_mouse: "카메라 없이 마우스로 둘러보기",
    cs_no_camera: "이 기기에서 카메라를 찾지 못했어요. 웹캠을 연결하거나 마우스로 둘러보세요.",
    cs_busy: "카메라를 다른 프로그램(줌·카톡 영상통화 등)이 쓰고 있어요. 그 프로그램을 끄고 다시 눌러 주세요.",
    cs_kakao: "카카오톡 안의 브라우저에서는 카메라가 안 될 수 있어요. <b>크롬·엣지·사파리</b>로 열어 주세요.",
    cs_open_ext: "다른 브라우저로 열기",
    cs_copy: "링크 복사",
    cs_copied: "링크를 복사했어요. 크롬·엣지 주소창에 붙여 넣으세요.",
  },
  en: {
    page_title: "Touch-Free Motion Ordering Kiosk",
    home: "⌂ Start",
    demo_note: "Class demo · Not affiliated with Lotteria",
    step_place: "Order type", step_menu: "Menu", step_confirm: "Review", step_pay: "Payment", step_done: "Done",
    promo_sub: "TOUCH-FREE ORDER",
    choose_place: "How would you like to order?",
    place_dine: "Eat in", place_takeout: "To go", place_delivery: "Delivery",
    combo: "Combo", bun_choice: "Bun", set_dessert: "Set side", set_drink: "Set drink", topping: "Topping",
    optional: "Optional", change_ok: "Changeable",
    place_hint: "☝️ Point with your index finger <b>held up</b>, then ✊ make a fist to press<br>👍 Hold a thumbs-up for 0.7 s to eat in",
    order_count: "Items", order_total: "Order total",
    clear_cart: "Clear all", checkout: "Pay",
    confirm_title: "Please review your order", pay_total: "Total",
    add_more: "Add more", qr_pay: "Pay with QR",
    qr_title: "Scan the QR code with your phone camera", qr_alt: "Payment QR (demo)",
    pay_wait: "Waiting for payment · <b id=\"pay-left\">{n}</b> s",
    pay_note: "Class demo — the QR only contains order details; no real payment is made",
    pay_done_btn: "Payment done (demo)",
    done_title: "Your order is complete", order_no: "Order number", to_start: "Start",
    back: "Back", staff: "Call staff",
    sheet_title: "Choose your options", chosen: "Your choice", sheet_total: "Total",
    cancel: "Cancel", add_to_order: "Add to order", ok: "OK",
    set_choice: "Single or set", required: "Required", quantity: "Quantity", basic: "Default",
    burger_only: "Burger only", set: "Set", single: "Single", one_piece: "1 item", info: "Info",
    fries: "Fries", cola: "Cola",
    cart_empty: "🛍️ Your order is empty.", cart_btn: "Cart",
    confirm_empty: "No items yet · 👎 to go back to the menu",
    toast_added: "🛒 Added {name}", toast_place: "{place} 👋 Please choose your menu",
    toast_cleared: "Order cleared", toast_need_item: "Please add a menu item first",
    toast_no_item: "No items in your order", toast_staff: "🔔 Staff called (demo)",
    toast_home: "Back to the start screen", toast_lang: "🌐 English",
    page_prev: "◀ Prev", page_next: "Next ▶", swipe_next: "Next category ▶", swipe_prev: "◀ Previous category", cmd_confirm: "👍 OK", cmd_back: "👎 Back",
    qr_text: "[Class demo · Not affiliated with Lotteria] Order {no} · {place} · {count} items · {total} · No real payment",
    done_sum: "{place} · {count} items · {total}",
    connecting: "Connecting…", disconnected: "Server disconnected — reconnecting",
    phone_cam: "Phone camera · ", tap_camera: "📷 Tap 'Start camera'", no_camera_mode: "No camera · mouse/keyboard mode",
    stats: "{fps} FPS · hands {hands}", off: "Off",
    mode_pose: "YOLO gestures + finger joints", mode_box: "YOLO gesture detection",
    src_finger: "Cursor: index fingertip", src_box: "Cursor: hand position",
    cam_none: "No camera", cam_none_sub: "Use mouse / keyboard", cam_alt: "Camera view",
    now_label: "Detected now", raise_hand: "Raise your hand", ignored: "Ignored",
    g_one: "Point", g_fist: "Press", g_palm: "Swipe", g_like: "Next step", g_dislike: "Back", g_peace: "Start",
    gd_one: "Index finger up", gd_fist: "Point, then fist", gd_palm: "Wave left/right",
    gd_hold: "Hold 0.7 s",
    cs_title: "Order with your own phone camera",
    cs_body: "Show hand gestures to the front camera to move the screen.<br>Stand your phone up and use it in <b>landscape</b>.",
    cs_btn: "Start camera", cs_msg: "Camera video is only used to recognize gestures and is not saved.",
    cs_no_support: "This browser doesn't support the camera. Make sure the link starts with https.",
    cs_denied: "Can't turn on the camera. Please allow camera access in your browser.",
    cs_title_pc: "Order with this computer's webcam",
    cs_body_pc: "Show hand gestures in front of the webcam to move the screen.<br>Stay <b>50cm–1m</b> from the camera so your hand is clearly visible.",
    pc_cam: "Webcam · ",
    local_ai: "Browser AI · ", ai_loading: "Downloading the AI model… (first time only, about 20MB)",
    ai_fail: "Couldn't load the AI model. Check your internet connection and refresh.",
    cs_mouse: "Browse with the mouse (no camera)",
    cs_no_camera: "No camera found on this device. Connect a webcam or browse with the mouse.",
    cs_busy: "Another app (Zoom, video call, etc.) is using the camera. Close it and try again.",
    cs_kakao: "The camera may not work inside KakaoTalk's browser. Please open this in <b>Chrome, Edge or Safari</b>.",
    cs_open_ext: "Open in another browser",
    cs_copy: "Copy link",
    cs_copied: "Link copied. Paste it into the Chrome or Edge address bar.",
  },
  ja: {
    page_title: "モーション認識 非接触注文キオスク",
    home: "⌂ 最初へ",
    demo_note: "授業用デモ・ロッテリアとは無関係",
    step_place: "ご注文方法", step_menu: "メニュー選択", step_confirm: "注文確認", step_pay: "お支払い", step_done: "完了",
    promo_sub: "TOUCH-FREE ORDER",
    choose_place: "ご注文方法を選んでください",
    place_dine: "店内でお召し上がり", place_takeout: "お持ち帰り", place_delivery: "デリバリー",
    combo: "コンボ", bun_choice: "バンズ", set_dessert: "セットのサイド", set_drink: "セットのドリンク", topping: "トッピング",
    optional: "任意", change_ok: "変更可",
    place_hint: "☝️ 人さし指を<b>上に立てて</b>さし、✊ グーにすると押せます<br>👍 親指を0.7秒キープで店内",
    order_count: "注文数", order_total: "合計金額",
    clear_cart: "全て取消", checkout: "お支払い",
    confirm_title: "ご注文内容をご確認ください", pay_total: "お支払い合計",
    add_more: "メニュー追加", qr_pay: "QR決済",
    qr_title: "スマホのカメラでQRコードを読み取ってください", qr_alt: "決済QR（デモ）",
    pay_wait: "お支払い待ち・あと <b id=\"pay-left\">{n}</b> 秒",
    pay_note: "授業用デモです — QRには注文情報の文字だけで、実際の決済は行われません",
    pay_done_btn: "決済完了（デモ）",
    done_title: "ご注文が完了しました", order_no: "注文番号", to_start: "最初へ",
    back: "戻る", staff: "スタッフ呼出",
    sheet_title: "オプションを選んでください", chosen: "選択内容", sheet_total: "合計",
    cancel: "キャンセル", add_to_order: "カートに入れる", ok: "確認",
    set_choice: "セット選択", required: "必須", quantity: "数量", basic: "基本",
    burger_only: "単品", set: "セット", single: "単品", one_piece: "1個", info: "ご案内",
    fries: "ポテト", cola: "コーラ",
    cart_empty: "🛍️ まだ注文がありません。", cart_btn: "カート",
    confirm_empty: "注文がありません · 👎 でメニューに戻ります",
    toast_added: "🛒 {name} を追加しました", toast_place: "{place} 👋 メニューを選んでください",
    toast_cleared: "注文を取り消しました", toast_need_item: "先にメニューを選んでください",
    toast_no_item: "注文がありません", toast_staff: "🔔 スタッフを呼びました（デモ）",
    toast_home: "最初の画面に戻りました", toast_lang: "🌐 日本語",
    page_prev: "◀ 前へ", page_next: "次へ ▶", swipe_next: "次のメニュー ▶", swipe_prev: "◀ 前のメニュー", cmd_confirm: "👍 確認", cmd_back: "👎 戻る",
    qr_text: "[授業用デモ・ロッテリアとは無関係] 注文番号 {no} · {place} · {count}個 · {total} · 実際の決済なし",
    done_sum: "{place} · {count}個 · {total}",
    connecting: "接続中…", disconnected: "サーバー接続が切れました — 再接続中",
    phone_cam: "スマホカメラ · ", tap_camera: "📷「カメラを起動」を押してください", no_camera_mode: "カメラなし · マウス／キーボード操作",
    stats: "{fps} FPS · 手 {hands}", off: "オフ",
    mode_pose: "YOLO ジェスチャー + 指の関節", mode_box: "YOLO ジェスチャー認識",
    src_finger: "カーソル: 人さし指の先", src_box: "カーソル: 手の位置",
    cam_none: "カメラなし", cam_none_sub: "マウス・キーボードで操作", cam_alt: "カメラ映像",
    now_label: "いま認識中", raise_hand: "手を上げてください", ignored: "無視",
    g_one: "さす", g_fist: "押す", g_palm: "めくる", g_like: "次へ", g_dislike: "戻る", g_peace: "最初へ",
    gd_one: "人さし指を上に", gd_fist: "さしてからグー", gd_palm: "手を左右に振る",
    gd_hold: "0.7秒キープ",
    cs_title: "自分のスマホのカメラで注文してみましょう",
    cs_body: "前面カメラに手のジェスチャーを見せると画面が動きます。<br>スマホを立てて<b>横向き</b>で使うと便利です。",
    cs_btn: "カメラを起動", cs_msg: "カメラ映像はジェスチャー認識だけに使い、保存しません。",
    cs_no_support: "このブラウザはカメラに対応していません。https のリンクか確認してください。",
    cs_denied: "カメラを起動できません。ブラウザのカメラ許可をオンにしてください。",
    cs_title_pc: "このパソコンのウェブカメラで注文してみましょう",
    cs_body_pc: "ウェブカメラの前で手のジェスチャーを見せると画面が動きます。<br>カメラから<b>50cm〜1m</b>離れて、手がよく見えるようにしてください。",
    pc_cam: "ウェブカメラ · ",
    local_ai: "ブラウザAI · ", ai_loading: "AIモデルをダウンロード中です…（初回のみ、約20MB）",
    ai_fail: "AIモデルを読み込めませんでした。インターネット接続を確認して再読み込みしてください。",
    cs_mouse: "カメラなしでマウスで見る",
    cs_no_camera: "この端末にカメラが見つかりません。ウェブカメラをつなぐか、マウスで見てください。",
    cs_busy: "ほかのアプリ（Zoom・ビデオ通話など）がカメラを使っています。終了してからもう一度押してください。",
    cs_kakao: "カカオトークの中のブラウザではカメラが使えないことがあります。<b>Chrome・Edge・Safari</b>で開いてください。",
    cs_open_ext: "ほかのブラウザで開く",
    cs_copy: "リンクをコピー",
    cs_copied: "リンクをコピーしました。Chrome・Edge のアドレスバーに貼り付けてください。",
  },
};

let LANG = "ko";

// 번역 문구 + {변수} 채우기. 없는 키는 한국어로 (번역 누락이 있어도 화면이 비지 않게)
function t(key, vars = {}) {
  const s = (I18N[LANG] && I18N[LANG][key]) ?? I18N.ko[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => (vars[k] ?? ""));
}

// 메뉴 데이터의 번역 필드 (없으면 한국어 원문)
function L(obj, field) {
  if (!obj) return "";
  const tr = obj.i18n && obj.i18n[LANG];
  return (tr && tr[field] !== undefined) ? tr[field] : obj[field];
}

// 가격: 한국어 7,500원 / English ₩7,500 / 日本語 7,500ウォン
function won(n) {
  const s = n.toLocaleString("en-US");
  if (LANG === "en") return "₩" + s;
  if (LANG === "ja") return s + "ウォン";
  return s + "원";
}

// 화면 틀의 고정 글자 바꾸기
function applyStaticText() {
  document.documentElement.lang = LANG;
  document.title = t("page_title");
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
  document.querySelectorAll("[data-i18n-alt]").forEach((el) => { el.alt = t(el.dataset.i18nAlt); });
  // 영어·일본어 화면에서도 '수업용 데모 · 롯데리아와 무관' 한국어 원문은 작게 남김 (프로젝트 규칙)
  const note = document.getElementById("ktop-note");
  // 실제 키오스크처럼 고른 언어로만 표시 (데모·무관 안내는 각 언어로 번역해 유지)
  if (note) note.textContent = t("demo_note");
  document.querySelectorAll("[data-lang]").forEach((el) => el.classList.toggle("on", el.dataset.lang === LANG));
  const lb = document.getElementById("lang-btn");
  if (lb) lb.textContent = "🌐 " + LANG.toUpperCase();
}
