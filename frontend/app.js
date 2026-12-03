(() => {
  const LOCAL_STORAGE_LANG_KEY = "voice_bridge_language";
  const LOCAL_STORAGE_EN_KEY = "voice_bridge_show_english";

  const state = {
    sessionId: null,
    selectedLang: localStorage.getItem(LOCAL_STORAGE_LANG_KEY) || "urdu", // "urdu" | "sindhi"
    get language() { return this.selectedLang; },
    set language(val) { this.selectedLang = val; },
    showEnglish: localStorage.getItem(LOCAL_STORAGE_EN_KEY) === "true",
    isListening: false,
    isHomeListening: false,
    recognition: null,
    homeRecognition: null,
    mediaRecorder: null,
    homeMediaRecorder: null,
    audioChunks: [],
    homeAudioChunks: [],
    lastAudioDataUrl: null,
    lastNativeText: "",
    lastEnText: "",
    currentSessionData: null,
    editingFieldKey: null,
    activeAudioFetchController: null,
    formSessionSeq: 0,
    requestSeq: 0,
    currentFormId: null,
  };

  // DOM Elements - Header & Views
  const toggleEnglishBtn = document.getElementById("toggle-english-btn");
  const englishToggleLabel = document.getElementById("english-toggle-label");
  const langBtns = document.querySelectorAll(".lang-btn");
  const appSubtitle = document.getElementById("app-subtitle");

  const homeView = document.getElementById("home-view");
  const activeFormView = document.getElementById("active-form-view");

  // DOM Elements - Home Screen
  const homeHeroTitle = document.getElementById("home-hero-title");
  const homeHeroSubtitleEn = document.getElementById("home-hero-subtitle-en");
  const homeWelcomePrompt = document.getElementById("home-welcome-prompt");
  const homeWelcomePromptEn = document.getElementById("home-welcome-prompt-en");
  const homeListenBtn = document.getElementById("home-listen-btn");
  const homeListenIcon = document.getElementById("home-listen-icon");
  const homeListenLabel = document.getElementById("home-listen-label");
  const homeMicBtn = document.getElementById("home-mic-btn");
  const homeMicStatusLabel = document.getElementById("home-mic-status-label");
  const homeMicHint = document.getElementById("home-mic-hint");
  const homeDiscoveryStatus = document.getElementById("home-discovery-status");
  const homeStatusSpinner = document.getElementById("home-status-spinner");
  const homeDiscoveryText = document.getElementById("home-discovery-text");
  const homeTextSearchForm = document.getElementById("home-text-search-form");
  const homeTextInput = document.getElementById("home-text-input");
  const homeTextSubmitBtn = document.getElementById("home-text-submit-btn");
  const prototypesHeading = document.getElementById("prototypes-heading");
  const compactUploadTitle = document.getElementById("compact-upload-title");
  const compactUploadSubtitleEn = document.getElementById("compact-upload-subtitle-en");
  const cameraInput = document.getElementById("camera-input");
  const fileInput = document.getElementById("file-input");
  const cameraBtnLabel = document.getElementById("camera-btn-label");
  const fileBtnLabel = document.getElementById("file-btn-label");
  const uploadStatus = document.getElementById("upload-status");

  // DOM Elements - Active Form Workspace
  const backToHomeBtn = document.getElementById("back-to-home-btn");
  const backBtnLabel = document.getElementById("back-btn-label");
  const activeFeeBadge = document.getElementById("active-fee-badge");
  const activeFeeText = document.getElementById("active-fee-text");
  const activeDocTypeBadge = document.getElementById("active-doc-type-badge");
  const activeFormTitle = document.getElementById("active-form-title");
  const activeFormTitleEn = document.getElementById("active-form-title-en");
  const progressTextLabel = document.getElementById("progress-text-label");
  const progressStepIndicator = document.getElementById("progress-step-indicator");
  const progressPercent = document.getElementById("progress-percent");
  const progressCounts = document.getElementById("progress-counts");
  const progressBarFill = document.getElementById("progress-bar-fill");

  const questionHeaderLabel = document.getElementById("question-header-label");
  const voiceToggleBtn = document.getElementById("voice-toggle-btn");
  const voiceBtnIcon = document.getElementById("voice-btn-icon");
  const voiceBtnLabel = document.getElementById("voice-btn-label");
  const soundWaveAnim = document.getElementById("sound-wave-anim");
  const assistantBubbleNative = document.getElementById("assistant-bubble-native");
  const assistantBubbleEn = document.getElementById("assistant-bubble-en");

  const userTranscriptCard = document.getElementById("user-transcript-card");
  const userTranscriptNative = document.getElementById("user-transcript-native");
  const userTranscriptEn = document.getElementById("user-transcript-en");
  const transcriptHeaderLabel = document.getElementById("transcript-header-label");
  const clarificationBadge = document.getElementById("clarification-badge");
  const clarificationBadgeText = document.getElementById("clarification-badge-text");

  const micBtn = document.getElementById("mic-btn");
  const micLabel = document.getElementById("mic-label");
  const micHint = document.getElementById("mic-hint");
  const textForm = document.getElementById("text-fallback-form");
  const textInput = document.getElementById("text-input");
  const sendTextBtn = document.getElementById("send-text-btn");

  const fieldsDetails = document.getElementById("fields-details");
  const fieldsHeading = document.getElementById("fields-heading");
  const fieldsConfirmedCount = document.getElementById("fields-confirmed-count");
  const fieldsList = document.getElementById("fields-list");

  const rulesDetails = document.getElementById("rules-details");
  const rulesSummaryTitle = document.getElementById("rules-summary-title");
  const rulesCountBadge = document.getElementById("rules-count-badge");
  const rulesList = document.getElementById("rules-list");

  const updatedFormContainer = document.getElementById("updated-form-container");
  const exportHeading = document.getElementById("export-heading");
  const exportSubheading = document.getElementById("export-subheading");
  const copyFormBtn = document.getElementById("copy-form-btn");
  const copyBtnLabel = document.getElementById("copy-btn-label");
  const printFormBtn = document.getElementById("print-form-btn");
  const printBtnLabel = document.getElementById("print-btn-label");
  const copyFeedbackToast = document.getElementById("copy-feedback-toast");

  const sheetDocTitle = document.getElementById("sheet-doc-title");
  const sheetMetaInfo = document.getElementById("sheet-meta-info");
  const sheetFeeBadge = document.getElementById("sheet-fee-badge");
  const sheetSummaryNative = document.getElementById("sheet-summary-native");
  const sheetSummaryEn = document.getElementById("sheet-summary-en");
  const sheetTableBody = document.getElementById("sheet-table-body");
  const sheetDisclaimerNative = document.getElementById("sheet-disclaimer-native");

  const audioPlayer = document.getElementById("gemini-audio-player");

  // I18N Dictionary
  const I18N = {
    urdu: {
      subtitle: "آواز کے ذریعے فارم اور کاغذات سمجھیں",
      homeHeroTitle: "آپ کو کون سا سرکاری فارم چاہیے؟",
      welcomePrompt: "خوش آمدید! آپ کو کون سا سرکاری فارم چاہیے؟ نیچے سبز بٹن دبائیں اور بولیں، جیسے سندھ ڈومیسائل یا بینظیر کفالت۔",
      welcomePromptEn: "Welcome! What government form do you need? Tap the microphone and say e.g. \"Sindh Domicile\" or \"BISP Kafalat\".",
      homeListenLabel: "Listen / آواز سنیں",
      homeStopListenLabel: "Stop / آواز بند کریں",
      homeMicReady: "Tap to Speak / بولیں",
      homeMicListening: "Listening... Tap to Stop / سن رہا ہوں... روکنے کے لیے دبائیں",
      homeMicHintDefault: "مائیکروفون دبائیں اور درکار فارم کا نام بولیں (اردو / سنڌي / English)",
      homeMicHintRecording: "صاف آواز میں فارم کا نام بتائیں، پھر روکنے کے لیے دبائیں",
      homeTextPlaceholder: "یا فارم کا نام یہاں لکھیں (جیسے ڈومیسائل، ب فارم، بینظیر)...",
      homeSearchBtn: "تلاش کریں / Search",
      prototypesHeading: "سرکاری فارم پروٹو ٹائپس (فوری انتخاب)",
      compactUploadTitle: "کاغذی فارم اسکین یا اپ لوڈ کریں",
      cameraLabel: "Take Photo / تصویر لیں",
      fileLabel: "Upload File / فائل چنیں",
      backBtnLabel: "واپس ہوم اسکرین / Home",
      questionHeader: "موجودہ سوال / Current Question:",
      micReady: "Tap to Speak / بولیں",
      micListening: "Listening... Tap to Stop / سن رہا ہوں... روکنے کے لیے دبائیں",
      micHintDefault: "مائیکروفون دبائیں اور صاف آواز میں جواب دیں",
      micHintRecording: "صاف آواز میں بولیں، پھر روکنے کے لیے دبائیں",
      micThinking: "Thinking... / جواب تیار ہو رہا ہے...",
      listenVoice: "Listen Voice / آواز سنیں",
      stopVoice: "Stop Voice / آواز بند کریں",
      sendBtn: "Send / بھیجیں",
      textPlaceholder: "یا یہاں لکھ کر جواب دیں (اردو / سنڌي / English)...",
      fieldsHeading: "فارم کے خانے اور معلومات (درست کرنے کے لیے دبائیں)",
      rulesTitle: "اہم ہدایات، فیس اور آخری تاریخیں",
      exportHeading: "مکمل شدہ مسودہ برآمد کریں",
      exportSubheading: "Review all filled fields below, copy formatted text, or print / save as PDF.",
      copyBtn: "Copy Filled Form / فارم کاپی کریں",
      printBtn: "Print / Save PDF / پرنٹ کریں",
      copyToast: "✅ Form copied to clipboard! / پُر شدہ فارم کاپی ہو گیا!",
      sheetDisclaimer: "نوٹ: یہ ایک تصدیق شدہ صوتی رہنمائی سے تیار کردہ مسودہ ہے۔ حتمی جمع کرانے کے لیے اصل سرکاری مہر، تصدیق یا دستخط درکار ہو سکتے ہیں۔",
      editBtn: "Edit / درست کریں",
      saveBtn: "Save / محفوظ کریں",
      cancelBtn: "Cancel / منسوخ",
      waitingStatus: "⏳ درکار ہے",
      confirmedStatus: "✅ تصدیق شدہ",
      emptyValue: "(ابھی درج نہیں ہوا)",
      transcriptHeader: "آپ نے کہا / What was heard:",
      clarificationWarning: "آواز واضح نہیں تھی / Please repeat clearly",
      prototypes: {
        domicile: {
          title: "سندھ ڈومیسائل اور پی آر سی (فارم پی)",
          agency: "ڈسٹرکٹ ایڈمنسٹریشن / ڈی سی آفس",
          fee: "سرکاری فیس: 200 روپے چالان",
          desc: "تعلیمی داخلوں اور سرکاری نوکریوں کے لیے لازمی سرٹیفکیٹ۔",
          isChallan: true,
        },
        bisp: {
          title: "بینظیر کفالت پروگرام / 8171 رجسٹریشن",
          agency: "بینظیر انکم سپورٹ پروگرام (مفت سروس)",
          fee: "سرکاری فیس: مفت (0 روپے)",
          desc: "مستحق خاندانوں کے لیے سہ ماہی مالی امداد اور کفالت وظیفہ۔",
          isChallan: false,
        },
        sehat: {
          title: "صحت سہولت کارڈ / ہسپتال علاج",
          agency: "صحت کارڈ پروگرام (مفت طبی علاج)",
          fee: "سرکاری فیس: مفت (0 روپے)",
          desc: "سرکاری اور نامزد نجی ہسپتالوں میں 10 لاکھ روپے تک مفت علاج۔",
          isChallan: false,
        },
        flood_relief: {
          title: "سندھ زرعی و سیلاب ریلیف سبسڈی",
          agency: "محکمہ ریونیو و ڈیزاسٹر مینجمنٹ",
          fee: "سرکاری فیس: مفت (0 روپے)",
          desc: "سیلاب سے متاثرہ کاشتکاروں کے لیے بیج، کھاد اور مالی معاوضہ۔",
          isChallan: false,
        },
      },
    },
    sindhi: {
      subtitle: "آواز جي ذريعي فارم ۽ ڪاغذ سمجھو",
      homeHeroTitle: "اوھان کي ڪھڙو سرڪاري فارم گھرجي؟",
      welcomePrompt: "ڀلي ڪري آيا! اوھان کي ڪھڙو سرڪاري فارم گھرجي؟ مائيڪروفون دٻايو ۽ چئو، جھڙوڪ 'سنڌ ڊوميسائل' يا 'بينظير ڪفالت'.",
      welcomePromptEn: "Welcome! What government form do you need? Tap the microphone and say e.g. \"Sindh Domicile\" or \"BISP Kafalat\".",
      homeListenLabel: "Listen / آواز ٻڌو",
      homeStopListenLabel: "Stop / آواز بند ڪريو",
      homeMicReady: "Tap to Speak / ڳالھايو",
      homeMicListening: "Listening... Tap to Stop / ٻڌي رھيو آھيان... روڪڻ لاءِ دٻايو",
      homeMicHintDefault: "مائيڪروفون دٻايو ۽ گھربل فارم جو نالو ڳالھايو (سنڌي / اردو / English)",
      homeMicHintRecording: "صاف آواز ۾ فارم جو نالو ٻڌايو، پوءِ روڪڻ لاءِ دٻايو",
      homeTextPlaceholder: "يا فارم جو نالو ھتي لکو (جھڙوڪ ڊوميسائل، بي فارم، بينظير)...",
      homeSearchBtn: "ڳوليو / Search",
      prototypesHeading: "سرڪاري فارم پروٽوٽائپ (فوري چونڊ)",
      compactUploadTitle: "ڪاغذي فارم اسڪين يا اپلوڊ ڪريو",
      cameraLabel: "Take Photo / فوٽو ڪڍو",
      fileLabel: "Upload File / فائل چنو",
      backBtnLabel: "واپس ھوم اسڪرين / Home",
      questionHeader: "ھاڻوڪو سوال / Current Question:",
      micReady: "Tap to Speak / ڳالھايو",
      micListening: "Listening... Tap to Stop / ٻڌي رھيو آھيان... روڪڻ لاءِ دٻايو",
      micHintDefault: "مائيڪروفون دٻايو ۽ صاف آواز ۾ جواب ڏيو",
      micHintRecording: "صاف آواز ۾ ڳالھايو، پوءِ روڪڻ لاءِ دٻايو",
      micThinking: "Thinking... / جواب تيار ٿي رھيو آھي...",
      listenVoice: "Listen Voice / آواز ٻڌو",
      stopVoice: "Stop Voice / آواز بند ڪريو",
      sendBtn: "Send / موڪليو",
      textPlaceholder: "يا ھتي لکي جواب ڏيو (سنڌي / اردو / English)...",
      fieldsHeading: "فارم جا خانا ۽ تفصيل (درست ڪرڻ لاءِ دٻايو)",
      rulesTitle: "اھم ھدايتون، فيس ۽ آخري تاريخون",
      exportHeading: "مڪمل ٿيل مسودو برآمد ڪريو",
      exportSubheading: "Review all filled fields below, copy formatted text, or print / save as PDF.",
      copyBtn: "Copy Filled Form / فارم ڪاپي ڪريو",
      printBtn: "Print / Save PDF / پرنٽ ڪريو",
      copyToast: "✅ Form copied to clipboard! / ڀريل فارم ڪاپي ٿي ويو!",
      sheetDisclaimer: "نوٽ: هي هڪ تصديق ٿيل آواز ذريعي تيار ڪيل مسودو آهي. اصل جمع ڪرائڻ وقت سرڪاري مهر، تصديق يا صحيح جي ضرورت ٿي سگهي ٿي.",
      editBtn: "Edit / درست ڪريو",
      saveBtn: "Save / محفوظ ڪريو",
      cancelBtn: "Cancel / رد ڪريو",
      waitingStatus: "⏳ گھربل",
      confirmedStatus: "✅ تصديق ٿيل",
      emptyValue: "(اڃا درج نه ٿيو)",
      transcriptHeader: "اوھان چيو / What was heard:",
      clarificationWarning: "آواز چٽو نه هو / مھرباني ڪري ورجايو",
      prototypes: {
        domicile: {
          title: "سنڌ ڊوميسائل ۽ پي آر سي (فارم پي)",
          agency: "ڊسٽرڪٽ ايڊمنسٽريشن / ڊي سي آفيس",
          fee: "سرڪاري فيس: 200 رپيا چالان",
          desc: "تعليمي داخلا ۽ سرڪاري نوڪرين لاءِ لازمي سرٽيفڪيٽ.",
          isChallan: true,
        },
        bisp: {
          title: "بينظير ڪفالت پروگرام / 8171 رجسٽريشن",
          agency: "بينظير انڪم سپورٽ پروگرام (مفت سروس)",
          fee: "سرڪاري فيس: مفت (0 رپيا)",
          desc: "مستحق خاندانن لاءِ ٽي ماهي مالي امداد ۽ ڪفالت وظيفو.",
          isChallan: false,
        },
        sehat: {
          title: "صحت سھولت ڪارڊ / اسپتال علاج",
          agency: "صحت ڪارڊ پروگرام (مفت طبي علاج)",
          fee: "سرڪاري فيس: مفت (0 رپيا)",
          desc: "سرڪاري ۽ نامزد نجي اسپتالن ۾ 10 لک رپين تائين مفت علاج.",
          isChallan: false,
        },
        flood_relief: {
          title: "سنڌ زرعي ۽ ٻوڏ رليف سبسڊي",
          agency: "محڪمو روينيو ۽ ڊزاسٽر مئنيجمينٽ",
          fee: "سرڪاري فيس: مفت (0 رپيا)",
          desc: "ٻوڏ متاثر آبادگارن لاءِ ٻج، ڀاڻ ۽ مالي معاوضو.",
          isChallan: false,
        },
      },
    },
  };

  // 1. Language & English View Handling
  function applyLanguage(lang) {
    state.selectedLang = lang === "sindhi" ? "sindhi" : "urdu";
    localStorage.setItem(LOCAL_STORAGE_LANG_KEY, state.selectedLang);
    document.body.setAttribute("data-language", state.selectedLang);

    if (activeFormView && activeFormView.hidden) {
      state.lastAudioDataUrl = null;
      state.lastNativeText = "";
      if (homeListenBtn) homeListenBtn.classList.remove("highlight");
    }

    const s = I18N[state.selectedLang];

    if (appSubtitle) appSubtitle.textContent = s.subtitle;
    if (homeHeroTitle) homeHeroTitle.textContent = s.homeHeroTitle;
    if (homeWelcomePrompt) homeWelcomePrompt.textContent = s.welcomePrompt;
    if (homeWelcomePromptEn) homeWelcomePromptEn.textContent = s.welcomePromptEn;
    if (homeListenLabel && !isAudioPlaying()) homeListenLabel.textContent = s.homeListenLabel;
    if (homeMicHint && !state.isHomeListening) homeMicHint.textContent = s.homeMicHintDefault;
    if (homeMicStatusLabel && !state.isHomeListening) homeMicStatusLabel.textContent = s.homeMicReady;
    if (homeTextInput) homeTextInput.placeholder = s.homeTextPlaceholder;
    if (homeTextSubmitBtn) homeTextSubmitBtn.textContent = s.homeSearchBtn;
    if (prototypesHeading) prototypesHeading.textContent = s.prototypesHeading;
    if (compactUploadTitle) compactUploadTitle.textContent = s.compactUploadTitle;
    if (cameraBtnLabel) cameraBtnLabel.textContent = s.cameraLabel;
    if (fileBtnLabel) fileBtnLabel.textContent = s.fileLabel;

    // Prototypes cards text
    if (s.prototypes) {
      Object.keys(s.prototypes).forEach((protoKey) => {
        const p = s.prototypes[protoKey];
        const titleEl = document.getElementById(`proto-title-${protoKey}`);
        const feeEl = document.getElementById(`proto-fee-${protoKey}`);
        const agencyEl = document.getElementById(`proto-agency-${protoKey}`);
        const descEl = document.getElementById(`proto-desc-${protoKey}`);

        if (titleEl) titleEl.textContent = p.title;
        if (feeEl) {
          feeEl.textContent = p.fee;
          feeEl.className = `proto-fee-badge ${p.isChallan ? "badge-challan" : "badge-free"}`;
        }
        if (agencyEl) agencyEl.textContent = p.agency;
        if (descEl) descEl.textContent = p.desc;
      });
    }

    // Active View texts
    if (backBtnLabel) backBtnLabel.textContent = s.backBtnLabel;
    if (questionHeaderLabel) questionHeaderLabel.textContent = s.questionHeader;
    if (sendTextBtn) sendTextBtn.textContent = s.sendBtn;
    if (textInput) textInput.placeholder = s.textPlaceholder;
    if (fieldsHeading) fieldsHeading.textContent = s.fieldsHeading;
    if (rulesSummaryTitle) rulesSummaryTitle.textContent = s.rulesTitle;
    if (exportHeading) exportHeading.textContent = s.exportHeading;
    if (copyBtnLabel) copyBtnLabel.textContent = s.copyBtn;
    if (printBtnLabel) printBtnLabel.textContent = s.printBtn;
    if (copyFeedbackToast) copyFeedbackToast.textContent = s.copyToast;
    if (sheetDisclaimerNative) sheetDisclaimerNative.textContent = s.sheetDisclaimer;
    if (transcriptHeaderLabel) transcriptHeaderLabel.textContent = s.transcriptHeader;
    if (clarificationBadgeText) clarificationBadgeText.textContent = s.clarificationWarning;

    if (!state.isListening && micLabel) {
      micLabel.textContent = s.micReady;
    }
    if (!state.isListening && micHint) {
      micHint.textContent = s.micHintDefault;
    }

    updateVoiceButtonLabel();

    langBtns.forEach((btn) => {
      const active = btn.dataset.lang === state.selectedLang;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    if (state.currentSessionData) {
      state.currentSessionData.language = state.selectedLang;
      if (activeFormView && !activeFormView.hidden) {
        renderSession(state.currentSessionData);
      }
    }
  }

  function setEnglishVisibility(show) {
    state.showEnglish = show;
    localStorage.setItem(LOCAL_STORAGE_EN_KEY, String(show));
    document.body.classList.toggle("hide-english", !show);
    if (toggleEnglishBtn) {
      toggleEnglishBtn.classList.toggle("active", show);
      toggleEnglishBtn.setAttribute("aria-pressed", String(show));
    }
    if (englishToggleLabel) {
      englishToggleLabel.textContent = show ? "English: On" : "English: Off";
    }
    if (state.currentSessionData) {
      renderSession(state.currentSessionData);
    }
  }

  if (toggleEnglishBtn) {
    toggleEnglishBtn.addEventListener("click", () => {
      setEnglishVisibility(!state.showEnglish);
    });
  }

  function handleLangButtonClick(btn) {
    if (!btn || !btn.dataset || !btn.dataset.lang) return;
    applyLanguage(btn.dataset.lang);
  }

  langBtns.forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      handleLangButtonClick(btn);
    });
  });

  document.addEventListener("click", (e) => {
    const btn = e.target && e.target.closest ? e.target.closest("[data-lang]") : null;
    if (btn) {
      handleLangButtonClick(btn);
    }
  });

  // Apply initial language & English settings
  applyLanguage(state.selectedLang);
  setEnglishVisibility(state.showEnglish);
  resetHomeMicUI();

  function showUploadStatus(message, isError = false) {
    if (!uploadStatus) return;
    uploadStatus.textContent = message;
    uploadStatus.classList.toggle("error", isError);
    uploadStatus.hidden = false;
  }

  function hideUploadStatus() {
    if (uploadStatus) uploadStatus.hidden = true;
  }

  // 2. View Transition Functions
  function showHomeView() {
    state.formSessionSeq++;
    state.currentFormId = null;
    state.currentSessionData = null;
    stopAudioPlayback();
    if (state.isListening) stopListeningUI();
    if (state.isHomeListening) stopHomeListeningUI();

    if (activeFormView) activeFormView.hidden = true;
    if (homeView) homeView.hidden = false;

    resetHomeMicUI();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function showActiveFormView(sessionData) {
    state.formSessionSeq++;
    const formId = (sessionData && (sessionData.matched_prototype || sessionData.session_id || sessionData.document_name)) || `form_${state.formSessionSeq}`;
    state.currentFormId = formId;
    stopAudioPlayback();
    if (state.isHomeListening) stopHomeListeningUI();

    if (homeView) homeView.hidden = true;
    if (activeFormView) activeFormView.hidden = false;

    if (sessionData) {
      renderSession(sessionData);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  if (backToHomeBtn) {
    backToHomeBtn.addEventListener("click", showHomeView);
  }

  // 3. Audio Playback Control
  function isAudioPlaying() {
    return audioPlayer && !audioPlayer.paused && !audioPlayer.ended && audioPlayer.currentTime > 0;
  }

  function updateVoiceButtonLabel() {
    const s = I18N[state.selectedLang];
    const playing = isAudioPlaying();

    if (voiceToggleBtn) {
      if (playing) {
        voiceToggleBtn.classList.add("playing");
        if (voiceBtnIcon) voiceBtnIcon.textContent = "⏹️";
        if (voiceBtnLabel) voiceBtnLabel.textContent = s.stopVoice;
        if (soundWaveAnim) soundWaveAnim.hidden = false;
      } else {
        voiceToggleBtn.classList.remove("playing");
        if (voiceBtnIcon) voiceBtnIcon.textContent = "🔊";
        if (voiceBtnLabel) voiceBtnLabel.textContent = s.listenVoice;
        if (soundWaveAnim) soundWaveAnim.hidden = true;
      }
    }

    if (homeListenBtn) {
      if (playing) {
        homeListenBtn.classList.add("playing");
        if (homeListenIcon) homeListenIcon.textContent = "⏹️";
        if (homeListenLabel) homeListenLabel.textContent = s.homeStopListenLabel;
      } else {
        homeListenBtn.classList.remove("playing");
        if (homeListenIcon) homeListenIcon.textContent = "🔊";
        if (homeListenLabel) homeListenLabel.textContent = s.homeListenLabel;
      }
    }
  }

  function stopAudioPlayback() {
    state.requestSeq++;
    if (state.activeAudioFetchController) {
      try {
        state.activeAudioFetchController.abort();
      } catch (_e) {}
      state.activeAudioFetchController = null;
    }
    if (audioPlayer) {
      audioPlayer.pause();
      try {
        audioPlayer.currentTime = 0;
        audioPlayer.src = "";
      } catch (_e) {}
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    updateVoiceButtonLabel();
  }

  function playNativeAudio(base64Audio, mimeType = "audio/wav") {
    stopAudioPlayback();
    if (!base64Audio) return;

    let audioUrl = `data:${mimeType};base64,${base64Audio}`;
    try {
      const binaryStr = atob(base64Audio);
      const bytes = new Uint8Array(binaryStr.length);
      for (let i = 0; i < binaryStr.length; i++) {
        bytes[i] = binaryStr.charCodeAt(i);
      }
      const blob = new Blob([bytes], { type: mimeType || "audio/mpeg" });
      if (state.lastAudioDataUrl && state.lastAudioDataUrl.startsWith("blob:")) {
        try { URL.revokeObjectURL(state.lastAudioDataUrl); } catch (_e) {}
      }
      audioUrl = URL.createObjectURL(blob);
    } catch (decodeErr) {
      console.warn("Base64 blob decode failed, falling back to data URI:", decodeErr);
    }
    state.lastAudioDataUrl = audioUrl;
    if (state.lastNativeText) {
      const activeLang = state.language || state.selectedLang || "urdu";
      _clientAudioCache.set(`${activeLang}:${state.lastNativeText.trim()}`, audioUrl);
    }
    audioPlayer.src = audioUrl;
    if (voiceToggleBtn) voiceToggleBtn.hidden = false;

    audioPlayer.play().then(() => {
      if (homeListenBtn) homeListenBtn.classList.remove("highlight");
      if (voiceToggleBtn) voiceToggleBtn.classList.remove("highlight");
      updateVoiceButtonLabel();
    }).catch((err) => {
      console.warn("Audio autoplay blocked by browser policy. Voice button highlighted for one-click listen:", err);
      if (homeListenBtn) homeListenBtn.classList.add("highlight");
      if (voiceToggleBtn) voiceToggleBtn.classList.add("highlight");
      updateVoiceButtonLabel();
    });
  }

  if (audioPlayer) {
    audioPlayer.addEventListener("playing", () => {
      if (homeListenBtn) homeListenBtn.classList.remove("highlight");
      if (voiceToggleBtn) voiceToggleBtn.classList.remove("highlight");
      updateVoiceButtonLabel();
    });
    audioPlayer.addEventListener("pause", updateVoiceButtonLabel);
    audioPlayer.addEventListener("ended", updateVoiceButtonLabel);
  }

  async function safeReadJson(response) {
    if (!response) return null;
    try {
      const text = await response.text();
      if (!text || !text.trim()) return null;
      try {
        return JSON.parse(text);
      } catch (err) {
        console.warn("Invalid JSON response:", text.slice(0, 200), err);
        return null;
      }
    } catch (readErr) {
      console.warn("Failed to read response text:", readErr);
      return null;
    }
  }
  const safeJsonParse = safeReadJson;

  const _clientAudioCache = new Map();

  async function speakText(text, lang) {
    const formId = arguments[2] !== undefined ? arguments[2] : null;
    const reqSeq = arguments[3] !== undefined ? arguments[3] : null;
    if (!text) return;
    const targetLang = lang || state.language || state.selectedLang || "urdu";
    state.lastNativeText = text;

    const clientCacheKey = `${targetLang}:${text.trim()}`;
    if (_clientAudioCache.has(clientCacheKey)) {
      const cachedUrl = _clientAudioCache.get(clientCacheKey);
      stopAudioPlayback();
      state.lastAudioDataUrl = cachedUrl;
      audioPlayer.src = cachedUrl;
      if (voiceToggleBtn) voiceToggleBtn.hidden = false;
      audioPlayer.play().catch((err) => console.warn("Cached audio playback blocked:", err));
      return;
    }

    const currentForm = formId !== null ? formId : state.currentFormId;
    const currentSeq = reqSeq !== null ? reqSeq : ++state.requestSeq;

    if (state.activeAudioFetchController) {
      try {
        state.activeAudioFetchController.abort();
      } catch (_e) {}
    }
    const controller = new AbortController();
    state.activeAudioFetchController = controller;

    try {
      const resp = await fetch("/api/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: text,
          language: targetLang,
          request_seq: currentSeq,
          form_id: currentForm,
          session_id: state.sessionId,
        }),
        signal: controller.signal,
      });

      const contentType = (resp.headers.get("content-type") || "").toLowerCase().trim();
      let data = null;

      if (!resp.ok) {
        console.warn(`TTS /api/speak request failed with status ${resp.status}`);
        if (homeListenBtn) homeListenBtn.classList.add("highlight");
        if (voiceToggleBtn) voiceToggleBtn.classList.add("highlight");
        fallbackBrowserTTS(text, null);
        return;
      }

      if (contentType.startsWith("audio/") || contentType.includes("octet-stream")) {
        const audioBlob = await resp.blob();
        if (controller.signal.aborted) return;
        if (currentSeq !== state.requestSeq || (currentForm !== null && currentForm !== state.currentFormId)) return;
        const blobUrl = URL.createObjectURL(audioBlob);
        state.lastAudioDataUrl = blobUrl;
        audioPlayer.src = blobUrl;
        audioPlayer.play().catch((err) => console.warn("Audio blob playback blocked:", err));
        return;
      } else {
        data = await safeReadJson(resp);
      }

      if (controller.signal.aborted) return;
      if (state.isHomeListening || state.isListening) return;

      // STALE CHECK: Drop if a newer request was issued or user navigated away/switched forms
      if (currentSeq !== state.requestSeq) {
        console.log(`Discarding stale audio: currentSeq ${currentSeq} != requestSeq ${state.requestSeq}`);
        return;
      }
      if (currentForm !== null && currentForm !== state.currentFormId) {
        console.log(`Discarding stale audio: formId ${currentForm} != currentFormId ${state.currentFormId}`);
        return;
      }

      if (data && data.audio_base64) {
        playNativeAudio(data.audio_base64, data.mime_type || "audio/mpeg");
      } else {
        console.warn("TTS /api/speak returned no audio data. Highlighting Listen button and falling back to browser TTS:", data);
        if (homeListenBtn) homeListenBtn.classList.add("highlight");
        if (voiceToggleBtn) voiceToggleBtn.classList.add("highlight");
        fallbackBrowserTTS(text, null);
      }
    } catch (err) {
      if (err.name === "AbortError") return;
      console.warn("TTS /api/speak request failed. Highlighting Listen button and attempting browser fallback:", err);
      if (homeListenBtn) homeListenBtn.classList.add("highlight");
      if (voiceToggleBtn) voiceToggleBtn.classList.add("highlight");
      fallbackBrowserTTS(text, null);
    } finally {
      if (state.activeAudioFetchController === controller) {
        state.activeAudioFetchController = null;
      }
    }
  }

  // Alias for backward compatibility
  const fetchAndPlaySpeech = speakText;

  // Welcome Audio on Home Screen
  if (homeListenBtn) {
    homeListenBtn.addEventListener("click", () => {
      homeListenBtn.classList.remove("highlight");
      if (isAudioPlaying()) {
        stopAudioPlayback();
      } else {
        if (state.lastAudioDataUrl) {
          audioPlayer.src = state.lastAudioDataUrl;
          audioPlayer.play().then(() => {
            updateVoiceButtonLabel();
          }).catch((err) => {
            console.warn("Home audio playback error:", err);
          });
          return;
        }
        const text = state.lastNativeText || (state.selectedLang === "sindhi"
          ? I18N.sindhi.welcomePrompt
          : I18N.urdu.welcomePrompt);
        speakText(text, state.language || state.selectedLang).catch((err) => {
          console.warn("Error playing welcome prompt:", err);
        });
      }
    });
  }

  // Active Screen Voice Button
  async function handleVoiceButtonClick() {
    if (voiceToggleBtn) voiceToggleBtn.classList.remove("highlight");
    if (isAudioPlaying()) {
      stopAudioPlayback();
      return;
    }

    if (state.lastAudioDataUrl) {
      audioPlayer.src = state.lastAudioDataUrl;
      audioPlayer.play().then(() => {
        updateVoiceButtonLabel();
      }).catch((err) => console.warn("Audio play error:", err));
      return;
    }

    const textToSpeak = state.lastNativeText ||
      (state.currentSessionData && (
        state.currentSessionData.first_prompt_native ||
        state.currentSessionData.first_prompt_ur ||
        state.currentSessionData.summary_native ||
        state.currentSessionData.summary_ur
      ));

    if (!textToSpeak) return;

    try {
      if (voiceBtnLabel) voiceBtnLabel.textContent = "Loading...";
      await speakText(textToSpeak, state.language || state.selectedLang, state.currentFormId);
    } catch (_e) {
      fallbackBrowserTTS(textToSpeak, state.lastEnText);
    }
  }

  if (voiceToggleBtn) {
    voiceToggleBtn.addEventListener("click", handleVoiceButtonClick);
  }

  function fallbackBrowserTTS(nativeText, enText) {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();

    const textToSpeak = nativeText || enText;
    if (!textToSpeak) return;

    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    utterance.lang = state.selectedLang === "sindhi" ? "sd" : "ur-PK";
    utterance.rate = 0.92;

    utterance.onstart = () => {
      if (voiceToggleBtn) {
        voiceToggleBtn.hidden = false;
        voiceToggleBtn.classList.add("playing");
      }
      if (voiceBtnIcon) voiceBtnIcon.textContent = "⏹️";
      if (voiceBtnLabel) voiceBtnLabel.textContent = I18N[state.selectedLang].stopVoice;
      if (soundWaveAnim) soundWaveAnim.hidden = false;
    };
    utterance.onend = updateVoiceButtonLabel;
    utterance.onerror = updateVoiceButtonLabel;

    window.speechSynthesis.speak(utterance);
  }

  function renderAssistantMessage(enText, nativeText, audioBase64, audioMime, shouldPlayAudio = true) {
    state.lastEnText = enText || "";
    state.lastNativeText = nativeText || "";

    if (assistantBubbleNative) {
      assistantBubbleNative.textContent = nativeText || "";
      assistantBubbleNative.dir = "rtl";
    }
    if (assistantBubbleEn) {
      assistantBubbleEn.textContent = enText || "";
    }

    if (voiceToggleBtn) voiceToggleBtn.hidden = false;
    updateVoiceButtonLabel();

    if (!shouldPlayAudio) return;

    if (audioBase64) {
      playNativeAudio(audioBase64, audioMime || "audio/wav");
    } else if (nativeText) {
      speakText(nativeText, state.language || state.selectedLang, state.currentFormId).catch((err) => {
        console.warn("Error speaking native text:", err);
      });
    }
  }

  // 4. Home Screen Voice Discovery & Search
  function resetHomeMicUI() {
    state.isHomeListening = false;
    if (homeMicBtn) {
      homeMicBtn.disabled = false;
      homeMicBtn.classList.remove("listening");
      homeMicBtn.classList.add("ready");
    }
    if (homeMicStatusLabel) {
      homeMicStatusLabel.textContent = I18N[state.selectedLang].homeMicReady;
    }
    if (homeMicHint) {
      homeMicHint.textContent = I18N[state.selectedLang].homeMicHintDefault;
    }
    if (homeDiscoveryStatus) {
      homeDiscoveryStatus.hidden = true;
    }
    if (homeStatusSpinner) {
      homeStatusSpinner.hidden = true;
    }
    if (homeDiscoveryText) {
      homeDiscoveryText.textContent = "";
    }
  }

  function stopHomeListeningUI() {
    state.isHomeListening = false;
    if (homeMicBtn) {
      homeMicBtn.classList.remove("listening");
      homeMicBtn.classList.add("ready");
    }
    if (homeMicStatusLabel) {
      homeMicStatusLabel.textContent = I18N[state.selectedLang].homeMicReady;
    }
  }

  async function sendHomeDiscovery({ userText = null, audioBlob = null }) {
    stopAudioPlayback();

    if (homeDiscoveryStatus) homeDiscoveryStatus.hidden = false;
    if (homeStatusSpinner) homeStatusSpinner.hidden = false;
    if (homeDiscoveryText) {
      homeDiscoveryText.textContent = state.selectedLang === "sindhi"
        ? "فارم ڳوليو پيو وڃي... مھرباني ڪري ترسو"
        : "فارم تلاش کیا جا رہا ہے... برائے مہربانی انتظار کریں";
    }
    if (homeMicBtn) homeMicBtn.disabled = true;

    const currentSeq = ++state.requestSeq;
    const formData = new FormData();
    formData.append("language", state.selectedLang);
    formData.append("include_audio", "false");
    formData.append("request_seq", currentSeq);
    if (userText) formData.append("user_text", userText);
    if (audioBlob) formData.append("audio", audioBlob, "home_voice.webm");

    try {
      const resp = await fetch("/api/discover-form", {
        method: "POST",
        body: formData,
      });
      const data = await safeReadJson(resp);
      if (!resp.ok || !data) {
        throw new Error((data && data.detail) || "Failed to find requested form");
      }

      if (homeStatusSpinner) homeStatusSpinner.hidden = true;

      const replyText = data.reply || data.reply_native || "";
      if (homeDiscoveryText) {
        homeDiscoveryText.textContent = replyText;
        homeDiscoveryText.dir = "rtl";
      }
      if (homeDiscoveryStatus) {
        homeDiscoveryStatus.hidden = false;
      }

      // If action === "open_form", transition into form workspace and auto-read form's prompt
      if (data.action === "open_form" && data.form_data) {
        stopAudioPlayback();
        resetHomeMicUI();
        showActiveFormView(data.form_data);

        const formSession = data.form_data;
        const bubbleNative = formSession.first_prompt_native || formSession.first_prompt_ur || formSession.summary_native || formSession.summary_ur || replyText;
        const bubbleEn = formSession.first_prompt_en || formSession.summary_en || data.reply_en;

        renderAssistantMessage(
          bubbleEn,
          bubbleNative,
          formSession.audio_base64 || data.audio_base64,
          formSession.audio_mime_type || data.audio_mime_type || "audio/wav",
          true
        );
      } else {
        // For list_forms and general_help: speak the reply aloud on the home screen!
        if (data.audio_base64) {
          playNativeAudio(data.audio_base64, data.audio_mime_type || "audio/wav");
        } else if (replyText) {
          speakText(replyText, state.language || state.selectedLang, null, currentSeq).catch((err) => {
            console.warn("Error speaking discovery reply:", err);
          });
        }

        // Stay on home screen with mic button ready for next voice command
        state.isHomeListening = false;
        if (homeMicBtn) {
          homeMicBtn.disabled = false;
          homeMicBtn.classList.remove("listening");
          homeMicBtn.classList.add("ready");
        }
        if (homeMicStatusLabel) {
          homeMicStatusLabel.textContent = I18N[state.selectedLang].homeMicReady;
        }
        if (homeMicHint) {
          homeMicHint.textContent = I18N[state.selectedLang].homeMicHintDefault;
        }
      }
    } catch (err) {
      if (homeStatusSpinner) homeStatusSpinner.hidden = true;
      if (homeDiscoveryText) {
        homeDiscoveryText.textContent = err.message || "Failed to find form. Please try again.";
      }
      if (homeMicBtn) homeMicBtn.disabled = false;
      stopHomeListeningUI();
    }
  }

  async function startHomeAudioRecording() {
    stopAudioPlayback();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.homeAudioChunks = [];
      try {
        state.homeMediaRecorder = new MediaRecorder(stream, { audioBitsPerSecond: 24000 });
      } catch (_recErr) {
        state.homeMediaRecorder = new MediaRecorder(stream);
      }

      state.homeMediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) state.homeAudioChunks.push(e.data);
      };

      state.homeMediaRecorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(state.homeAudioChunks, { type: "audio/webm" });
        stopHomeListeningUI();
        sendHomeDiscovery({ audioBlob: blob }).catch((err) => {
          console.warn("Home discovery audio error:", err);
        });
      };

      state.homeMediaRecorder.start();
      state.isHomeListening = true;
      if (homeMicBtn) {
        homeMicBtn.classList.remove("ready");
        homeMicBtn.classList.add("listening");
      }
      if (homeMicStatusLabel) {
        homeMicStatusLabel.textContent = I18N[state.selectedLang].homeMicListening;
      }
      if (homeMicHint) {
        homeMicHint.textContent = I18N[state.selectedLang].homeMicHintRecording;
      }
      if (homeDiscoveryStatus) homeDiscoveryStatus.hidden = false;
      if (homeStatusSpinner) homeStatusSpinner.hidden = false;
      if (homeDiscoveryText) {
        homeDiscoveryText.textContent = state.selectedLang === "sindhi"
          ? "سنڌيءَ ۾ ٻڌي رھيو آھيان... پورو ٿيڻ تي دٻايو"
          : "اردو میں سن رہا ہوں... مکمل ہونے پر دبائیں";
      }
    } catch (_err) {
      stopHomeListeningUI();
      if (homeDiscoveryStatus) homeDiscoveryStatus.hidden = false;
      if (homeDiscoveryText) {
        homeDiscoveryText.textContent = "Microphone access denied. Please type your request below.";
      }
    }
  }

  if (homeMicBtn) {
    homeMicBtn.addEventListener("click", () => {
      stopAudioPlayback();

      if (state.isHomeListening) {
        if (state.homeMediaRecorder && state.homeMediaRecorder.state === "recording") {
          state.homeMediaRecorder.stop();
        }
        return;
      }

      startHomeAudioRecording();
    });
  }

  if (homeTextSearchForm) {
    homeTextSearchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const val = homeTextInput ? homeTextInput.value.trim() : "";
      if (!val) return;
      if (homeTextInput) homeTextInput.value = "";
      sendHomeDiscovery({ userText: val }).catch((err) => {
        console.warn("Home discovery text search error:", err);
      });
    });
  }

  // 5. One-Click Sample Document Handler & 2x2 Prototypes
  async function loadSampleDocument(sampleType) {
    stopAudioPlayback();
    state.formSessionSeq++;
    state.currentFormId = sampleType;
    const thisFormId = sampleType;
    const waitMsg = state.selectedLang === "sindhi"
      ? `نمونو لوڊ ٿي رھيو آھي (${sampleType})...`
      : `نمونہ فارم تیار کیا جا رہا ہے (${sampleType})...`;

    showUploadStatus(waitMsg);

    try {
      const resp = await fetch("/api/sample-document", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_type: sampleType,
          language: state.selectedLang,
          include_audio: false,
        }),
      });

      const data = await safeReadJson(resp);
      if (!resp.ok || !data) {
        throw new Error((data && data.detail) || "Failed to load sample document");
      }

      if (state.currentFormId !== thisFormId) {
        return; // Stale: User clicked another form in the meantime
      }

      hideUploadStatus();
      showActiveFormView(data);

      const bubbleNative = data.first_prompt_native || data.first_prompt_ur || data.summary_native || data.summary_ur;
      const bubbleEn = data.first_prompt_en || data.summary_en;

      renderAssistantMessage(bubbleEn, bubbleNative, data.audio_base64, data.audio_mime_type, true);
    } catch (err) {
      showUploadStatus(err.message || "Failed to load sample document", true);
    }
  }

  // Wire up 2x2 Prototype Cards & Start Buttons
  const prototypeCards = document.querySelectorAll(".prototype-card");
  prototypeCards.forEach((card) => {
    card.addEventListener("click", (e) => {
      // Don't double trigger if select button clicked
      if (e.target.closest(".proto-select-btn")) return;
      const proto = card.dataset.prototype;
      if (proto) {
        loadSampleDocument(proto).catch((err) => {
          console.warn("Error loading sample document:", err);
        });
      }
    });
  });

  const protoSelectBtns = document.querySelectorAll(".proto-select-btn");
  protoSelectBtns.forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const proto = btn.dataset.prototype;
      if (proto) {
        loadSampleDocument(proto).catch((err) => {
          console.warn("Error loading sample document:", err);
        });
      }
    });
  });

  // 6. Paper File & Camera Upload Handling
  async function compressImageFile(file, maxWidth = 1280, quality = 0.8) {
    if (!file || !file.type.startsWith("image/")) {
      return file;
    }
    return new Promise((resolve) => {
      const img = new Image();
      const objectUrl = URL.createObjectURL(file);
      img.onload = () => {
        URL.revokeObjectURL(objectUrl);
        let { width, height } = img;
        if (width <= maxWidth && file.size < 400 * 1024) {
          resolve(file);
          return;
        }
        if (width > maxWidth) {
          height = Math.round((height * maxWidth) / width);
          width = maxWidth;
        }
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, width, height);
        canvas.toBlob(
          (blob) => {
            if (!blob || blob.size >= file.size) {
              resolve(file);
            } else {
              const compressed = new File([blob], file.name.replace(/\.[^.]+$/, ".jpg"), {
                type: "image/jpeg",
                lastModified: Date.now(),
              });
              resolve(compressed);
            }
          },
          "image/jpeg",
          quality
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(objectUrl);
        resolve(file);
      };
      img.src = objectUrl;
    });
  }

  async function handleFileUpload(file) {
    if (!file) return;
    stopAudioPlayback();
    state.formSessionSeq++;
    const thisUploadId = `upload_${state.formSessionSeq}_${file.name}`;
    state.currentFormId = thisUploadId;

    const waitMsg = state.selectedLang === "sindhi"
      ? `Analyzing "${file.name}"... / دستاويز جو جائزو ورتو پيو وڃي...`
      : `Analyzing "${file.name}"... / دستاویز کا جائزہ لیا جا رہا ہے...`;

    showUploadStatus(waitMsg);

    try {
      const processedFile = await compressImageFile(file);
      const formData = new FormData();
      formData.append("file", processedFile);
      formData.append("language", state.selectedLang);
      formData.append("include_audio", "false");
      formData.append("form_id", thisUploadId);
      formData.append("request_seq", state.requestSeq);

      const resp = await fetch("/api/analyze-document", {
        method: "POST",
        body: formData,
      });
      const data = await safeReadJson(resp);
      if (!resp.ok || !data) {
        throw new Error((data && data.detail) || "Failed to analyze document");
      }

      if (state.currentFormId !== thisUploadId) {
        return; // Stale: User switched or opened another form
      }

      hideUploadStatus();
      showActiveFormView(data);

      const bubbleNative = data.first_prompt_native || data.first_prompt_ur || data.summary_native || data.summary_ur;
      const bubbleEn = data.first_prompt_en || data.summary_en;

      renderAssistantMessage(bubbleEn, bubbleNative, data.audio_base64, data.audio_mime_type, true);
    } catch (err) {
      showUploadStatus(err.message || "Upload failed", true);
    }
  }

  if (cameraInput) {
    cameraInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleFileUpload(e.target.files[0]).catch((err) => {
          console.warn("Camera upload error:", err);
        });
      }
    });
  }
  if (fileInput) {
    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleFileUpload(e.target.files[0]).catch((err) => {
          console.warn("File upload error:", err);
        });
      }
    });
  }

  // 7. Active Workspace: Render Session & Progress
  function renderSession(session) {
    state.sessionId = session.session_id;
    state.currentSessionData = session;

    if (session.language && session.language !== state.selectedLang) {
      session.language = state.selectedLang;
    }

    // Enable interaction buttons
    if (micBtn) {
      micBtn.disabled = false;
      micLabel.textContent = I18N[state.selectedLang].micReady;
    }
    if (textInput) textInput.disabled = false;
    if (sendTextBtn) sendTextBtn.disabled = false;

    // Document Titles
    if (activeFormTitle) {
      activeFormTitle.textContent = session.document_name || "Official Form";
    }
    if (activeFormTitleEn) {
      activeFormTitleEn.textContent = session.document_name_en || session.document_name || "";
    }

    // Document Type Badge
    if (activeDocTypeBadge) {
      if (session.document_type) {
        activeDocTypeBadge.textContent = session.document_type;
        activeDocTypeBadge.hidden = false;
      } else {
        activeDocTypeBadge.hidden = true;
      }
    }

    // Official Fee & Anti-Fraud Badge
    const officialFee = (state.showEnglish && session.official_fee_en)
      ? session.official_fee_en
      : (session.official_fee || session.official_fee_en || "");

    if (activeFeeBadge && activeFeeText) {
      if (officialFee) {
        activeFeeText.textContent = officialFee;
        const isFree = /مفت|free|0/i.test(officialFee);
        activeFeeBadge.className = `fee-anti-fraud-badge ${isFree ? "badge-free" : "badge-challan"}`;
        activeFeeBadge.hidden = false;
      } else {
        activeFeeBadge.hidden = true;
      }
    }

    // Rules Section
    const rules = Array.isArray(session.rules) ? session.rules : [];
    if (rulesDetails) {
      if (rules.length > 0) {
        rulesDetails.hidden = false;
        if (rulesCountBadge) rulesCountBadge.textContent = String(rules.length);
        if (rulesList) {
          rulesList.innerHTML = "";
          rules.forEach((rule) => {
            const li = document.createElement("li");
            li.className = `rule-item ${rule.importance === "critical" ? "critical" : ""}`;

            const nat = document.createElement("div");
            nat.className = "native-text";
            nat.dir = "rtl";
            nat.textContent = rule.rule_native || rule.rule_ur || "";

            const en = document.createElement("div");
            en.className = "english-text";
            en.style.fontSize = "0.85rem";
            en.style.color = "var(--text-dim)";
            en.textContent = rule.rule_en || "";

            li.append(nat, en);
            rulesList.appendChild(li);
          });
        }
      } else {
        rulesDetails.hidden = true;
      }
    }

    // Fields & Step Progress Calculation
    const fields = session.fields || [];
    const totalFields = fields.length;
    const confirmedFields = fields.filter((f) => f.status === "confirmed" && f.confirmed_value && f.confirmed_value.trim()).length;
    const currentStep = Math.min(confirmedFields + 1, Math.max(totalFields, 1));
    const pct = totalFields > 0 ? Math.round((confirmedFields / totalFields) * 100) : 0;

    if (progressCounts) progressCounts.textContent = `${confirmedFields} / ${totalFields}`;
    if (progressPercent) progressPercent.textContent = `${pct}%`;
    if (progressBarFill) progressBarFill.style.width = `${pct}%`;

    if (progressStepIndicator) {
      const stepStr = state.selectedLang === "sindhi"
        ? `خانو ${currentStep} مان ${totalFields}`
        : `خانہ ${currentStep} از ${totalFields}`;
      progressStepIndicator.textContent = stepStr;
    }

    if (fieldsConfirmedCount) {
      fieldsConfirmedCount.textContent = `${confirmedFields} / ${totalFields}`;
    }

    // Render Field Items with Inline Editing
    renderFieldsList(fields);

    // Export Container Visibility
    if (updatedFormContainer) {
      updatedFormContainer.hidden = totalFields === 0;
    }

    // Render Official Form Sheet
    renderOfficialFormSheet(session, fields, officialFee);
  }

  function renderFieldsList(fields) {
    if (!fieldsList) return;
    fieldsList.innerHTML = "";
    const s = I18N[state.selectedLang];

    fields.forEach((field) => {
      const isConfirmed = field.status === "confirmed" && field.confirmed_value && field.confirmed_value.trim();
      const isEditing = state.editingFieldKey === field.field_key;

      const li = document.createElement("li");
      li.className = `field-item ${isConfirmed ? "confirmed" : ""}`;

      // Top row: labels & status
      const topRow = document.createElement("div");
      topRow.className = "field-top-row";

      const labelGroup = document.createElement("div");
      labelGroup.className = "field-label-group";

      const nativeLabel = document.createElement("div");
      nativeLabel.className = "field-native-label";
      nativeLabel.dir = "rtl";
      nativeLabel.textContent = field.label_native || field.label_ur || field.label_en;

      const enLabel = document.createElement("div");
      enLabel.className = "field-en-label english-text";
      enLabel.textContent = field.label_en;

      labelGroup.append(nativeLabel, enLabel);

      const desc = field.description_native || field.description_ur;
      if (desc) {
        const descEl = document.createElement("div");
        descEl.className = "field-desc";
        descEl.dir = "rtl";
        descEl.textContent = desc;
        labelGroup.appendChild(descEl);
      }

      const statusBadge = document.createElement("span");
      statusBadge.className = "field-status-badge";
      statusBadge.textContent = isConfirmed ? s.confirmedStatus : s.waitingStatus;

      topRow.append(labelGroup, statusBadge);
      li.appendChild(topRow);

      // Value & Inline edit row
      const valRow = document.createElement("div");
      valRow.className = "field-value-row";

      if (isEditing) {
        const editForm = document.createElement("form");
        editForm.className = "inline-edit-form";
        editForm.autocomplete = "off";

        const input = document.createElement("input");
        input.type = "text";
        input.className = "inline-edit-input";
        input.value = field.confirmed_value || "";
        input.placeholder = s.textPlaceholder;
        input.autofocus = true;

        const saveBtn = document.createElement("button");
        saveBtn.type = "submit";
        saveBtn.className = "save-inline-btn";
        saveBtn.textContent = s.saveBtn;

        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "cancel-inline-btn";
        cancelBtn.textContent = s.cancelBtn;

        cancelBtn.addEventListener("click", () => {
          state.editingFieldKey = null;
          renderFieldsList(state.currentSessionData.fields);
        });

          editForm.addEventListener("submit", (e) => {
            e.preventDefault();
            const newVal = input.value.trim();
            saveFieldManualUpdate(field.field_key, newVal).catch((err) => {
              console.warn("Field manual update error:", err);
            });
          });

        editForm.append(input, saveBtn, cancelBtn);
        valRow.appendChild(editForm);
      } else {
        const valDisplay = document.createElement("div");
        valDisplay.className = `field-value-display ${field.confirmed_value ? "" : "empty"}`;
        valDisplay.textContent = field.confirmed_value || s.emptyValue;

        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "inline-edit-btn";
        editBtn.innerHTML = `✏️ <span>${s.editBtn}</span>`;
        editBtn.title = "Click to edit this field directly";

        editBtn.addEventListener("click", () => {
          state.editingFieldKey = field.field_key;
          renderFieldsList(fields);
        });

        valRow.append(valDisplay, editBtn);
      }

      li.appendChild(valRow);
      fieldsList.appendChild(li);
    });
  }

  async function saveFieldManualUpdate(fieldKey, value) {
    if (!state.sessionId) return;
    try {
      const resp = await fetch(`/api/sessions/${state.sessionId}/fields/${fieldKey}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmed_value: value }),
      });
      const updatedSession = await safeReadJson(resp);
      if (!resp.ok || !updatedSession) {
        throw new Error((updatedSession && updatedSession.detail) || "Failed to update field.");
      }
      state.editingFieldKey = null;
      renderSession(updatedSession);
    } catch (err) {
      alert("Error saving field: " + err.message);
    }
  }

  // 8. Render Printable Official Form Sheet
  function renderOfficialFormSheet(session, fields, officialFee) {
    if (sheetDocTitle) sheetDocTitle.textContent = session.document_name || "Official Form";
    if (sheetMetaInfo) {
      sheetMetaInfo.textContent = `Type: ${session.document_type || "Government Notice"} | Ref ID: ${session.session_id.slice(0, 8)}`;
    }

    if (sheetFeeBadge && officialFee) {
      sheetFeeBadge.textContent = `🛡️ ${officialFee}`;
      const isFree = /مفت|free|0/i.test(officialFee);
      sheetFeeBadge.className = `fee-anti-fraud-badge ${isFree ? "badge-free" : "badge-challan"}`;
      sheetFeeBadge.hidden = false;
    } else if (sheetFeeBadge) {
      sheetFeeBadge.hidden = true;
    }

    if (sheetSummaryNative) {
      sheetSummaryNative.textContent = session.summary_native || session.summary_ur || "";
    }
    if (sheetSummaryEn) {
      sheetSummaryEn.textContent = session.summary_en || "";
    }

    if (!sheetTableBody) return;
    sheetTableBody.innerHTML = "";
    fields.forEach((field, index) => {
      const tr = document.createElement("tr");

      const tdIndex = document.createElement("td");
      tdIndex.textContent = String(index + 1);

      const tdName = document.createElement("td");
      const nat = document.createElement("div");
      nat.className = "sheet-field-native";
      nat.dir = "rtl";
      nat.textContent = field.label_native || field.label_ur || field.label_en;

      const en = document.createElement("div");
      en.className = "sheet-field-en english-text";
      en.textContent = field.label_en;
      tdName.append(nat, en);

      const tdVal = document.createElement("td");
      if (field.confirmed_value && field.confirmed_value.trim()) {
        tdVal.className = "sheet-val-text";
        tdVal.textContent = field.confirmed_value;
      } else {
        tdVal.className = "sheet-val-empty";
        tdVal.textContent = I18N[state.selectedLang].emptyValue;
      }

      tr.append(tdIndex, tdName, tdVal);
      sheetTableBody.appendChild(tr);
    });
  }

  // 9. Active Workspace Voice Turn & Fallback
  async function sendVoiceTurn({ userText = null, audioBlob = null }) {
    if (!state.sessionId) return;
    stopAudioPlayback();

    const thisFormId = state.currentFormId;
    const thisReqSeq = ++state.requestSeq;

    if (micHint) micHint.textContent = I18N[state.selectedLang].micThinking;
    if (micBtn) micBtn.disabled = true;

    const formData = new FormData();
    formData.append("session_id", state.sessionId);
    formData.append("language", state.selectedLang);
    formData.append("include_audio", "false");
    formData.append("form_id", thisFormId || state.sessionId || "");
    formData.append("request_seq", thisReqSeq);
    if (userText) formData.append("user_text", userText);
    if (audioBlob) formData.append("audio", audioBlob, "voice.webm");

    try {
      const resp = await fetch("/api/voice-turn", {
        method: "POST",
        body: formData,
      });
      const data = await safeReadJson(resp);
      if (!resp.ok || !data) {
        throw new Error((data && data.detail) || "Voice turn failed");
      }

      if (thisFormId && state.currentFormId !== thisFormId) {
        return; // Stale turn response, user switched forms
      }

      // Display transcribed user speech and clarification indicator
      if (userTranscriptCard && (data.user_transcript_native || data.user_transcript_en || userText)) {
        const transNative = data.user_transcript_native || data.user_transcript_ur || userText || "";
        const transEn = data.user_transcript_en || "";
        if (userTranscriptNative) userTranscriptNative.textContent = transNative;
        if (userTranscriptEn) userTranscriptEn.textContent = transEn ? `"${transEn}"` : "";

        const needsClarify = Boolean(data.needs_clarification);
        userTranscriptCard.classList.toggle("has-clarification", needsClarify);
        if (clarificationBadge) {
          clarificationBadge.hidden = !needsClarify;
          if (needsClarify && clarificationBadgeText) {
            clarificationBadgeText.textContent = I18N[state.selectedLang].clarificationWarning;
          }
        }
        userTranscriptCard.hidden = false;
      }

      renderSession(data);
      renderAssistantMessage(
        data.reply_en,
        data.reply_native || data.reply_ur,
        data.audio_base64,
        data.audio_mime_type,
        true
      );
      if (micHint) micHint.textContent = I18N[state.selectedLang].micHintDefault;
    } catch (err) {
      showUploadStatus(err.message || "Error processing voice turn", true);
      if (micBtn) micBtn.disabled = false;
      if (micHint) micHint.textContent = "Please try again / ٻيھر ڪوشش ڪريو";
    }
  }

  function stopListeningUI() {
    state.isListening = false;
    if (micBtn) {
      micBtn.classList.remove("listening");
      micLabel.textContent = I18N[state.selectedLang].micReady;
    }
  }

  async function startAudioFallback() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.audioChunks = [];
      try {
        state.mediaRecorder = new MediaRecorder(stream, { audioBitsPerSecond: 24000 });
      } catch (_recErr) {
        state.mediaRecorder = new MediaRecorder(stream);
      }
      state.mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) state.audioChunks.push(e.data);
      };
      state.mediaRecorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(state.audioChunks, { type: "audio/webm" });
        stopListeningUI();
        sendVoiceTurn({ audioBlob: blob }).catch((err) => {
          console.warn("Voice turn audio error:", err);
        });
      };
      state.mediaRecorder.start();
      state.isListening = true;
      if (micBtn) {
        micBtn.classList.add("listening");
        micLabel.textContent = I18N[state.selectedLang].micListening;
      }
      if (micHint) micHint.textContent = I18N[state.selectedLang].micHintRecording;
    } catch (_err) {
      stopListeningUI();
      showUploadStatus("Microphone access denied. You can type below instead.", true);
    }
  }

  if (micBtn) {
    micBtn.addEventListener("click", () => {
      if (!state.sessionId) return;
      stopAudioPlayback();

      if (state.isListening) {
        if (state.recognition) {
          state.recognition.stop();
        } else if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
          state.mediaRecorder.stop();
        }
        return;
      }

      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition || state.selectedLang === "sindhi") {
        startAudioFallback();
        return;
      }

      const recognition = new SpeechRecognition();
      state.recognition = recognition;
      recognition.lang = state.selectedLang === "sindhi" ? "sd-PK" : "ur-PK";
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;

      recognition.onstart = () => {
        state.isListening = true;
        micBtn.classList.add("listening");
        micLabel.textContent = I18N[state.selectedLang].micListening;
        micHint.textContent = state.selectedLang === "sindhi" ? "سنڌيءَ ۾ ٻڌي رھيو آھيان..." : "اردو میں سن رہا ہوں...";
      };

      recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        stopListeningUI();
        sendVoiceTurn({ userText: transcript }).catch((err) => {
          console.warn("Voice turn transcript error:", err);
        });
      };

      recognition.onerror = () => {
        stopListeningUI();
        state.recognition = null;
        startAudioFallback();
      };

      recognition.onend = () => {
        if (state.isListening) stopListeningUI();
        state.recognition = null;
      };

      recognition.start();
    });
  }

  if (textForm) {
    textForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const val = textInput ? textInput.value.trim() : "";
      if (!val || !state.sessionId) return;
      if (textInput) textInput.value = "";
      sendVoiceTurn({ userText: val }).catch((err) => {
        console.warn("Voice turn text submit error:", err);
      });
    });
  }

  // 10. Copy Filled Form & Print / Save PDF Actions
  if (copyFormBtn) {
    copyFormBtn.addEventListener("click", () => {
      if (!state.currentSessionData) return;
      const session = state.currentSessionData;
      const fields = session.fields || [];

      const lines = [
        `==================================================`,
        `VOICE BRIDGE - ASSISTED FORM SUMMARY`,
        `دستاویز / Document: ${session.document_name || "Official Form"}`,
        `قسم / Type: ${session.document_type || "N/A"}`,
        `سرکاری فیس / Fee: ${session.official_fee || session.official_fee_en || "N/A"}`,
        `تاریخ / Date: ${new Date().toLocaleString()}`,
        `==================================================`,
        ``,
        `--- فیلڈز اور تفصیلات / FILLED FIELDS ---`,
      ];

      fields.forEach((f, idx) => {
        const label = f.label_native || f.label_ur || f.label_en;
        const val = f.confirmed_value ? f.confirmed_value : "(خالی / Not filled)";
        lines.push(`${idx + 1}. ${label} [${f.label_en}]: ${val}`);
      });

      lines.push(``);
      lines.push(`--------------------------------------------------`);
      lines.push(`نوٹ / NOTICE:`);
      lines.push(I18N[state.selectedLang].sheetDisclaimer);
      lines.push(`Verified Voice-Guided Draft prepared with Literacy Bridge.`);
      lines.push(`==================================================`);

      const formattedText = lines.join("\n");
      navigator.clipboard.writeText(formattedText).then(() => {
        if (copyFeedbackToast) {
          copyFeedbackToast.hidden = false;
          setTimeout(() => {
            copyFeedbackToast.hidden = true;
          }, 3500);
        }
      }).catch((err) => {
        console.error("Clipboard copy failed:", err);
        alert("Could not copy automatically. You can print instead.");
      });
    });
  }

  if (printFormBtn) {
    printFormBtn.addEventListener("click", () => {
      window.print();
    });
  }
})();
