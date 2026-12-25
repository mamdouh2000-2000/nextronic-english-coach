Nextronic English Coach — Persistent Memory Upgrade

الملفات:
- voice_test.py: مساعد Gemini Live الصوتي مع ذاكرة مستمرة.
- memory_store.py: قاعدة SQLite المحلية، وحفظ المحادثات والذاكرة التعليمية.
- memory_manager.py: عرض الذاكرة وإضافة الذكريات وتصدير البيانات.

التركيب على Windows:
1) احتفظ بنسخة احتياطية من voice_test.py الحالي.
2) فك الضغط عن الحزمة.
3) انسخ الملفات الثلاثة .py إلى:
   %USERPROFILE%\nextronic-english-coach
   واستبدل voice_test.py فقط؛ أضف الملفين الآخرين إلى نفس المجلد.
4) افتح CMD:
   cd %USERPROFILE%\nextronic-english-coach
   .venv\Scripts\activate.bat
   python voice_test.py
5) تُنشأ قاعدة البيانات تلقائيًا باسم english_coach_memory.sqlite3 بجوار ملفات البرنامج.

أوامر إدارة الذاكرة:
  python memory_manager.py status
  python memory_manager.py memories
  python memory_manager.py vocabulary
  python memory_manager.py corrections
  python memory_manager.py observations
  python memory_manager.py sessions
  python memory_manager.py transcript
  python memory_manager.py add "يفضل المستخدم محادثات إنجليزية طبيعية مع تصحيح لطيف" --category preference --importance 5
  python memory_manager.py reviewed "word"
  python memory_manager.py export

البيانات:
- نصوص الكلام وردود المساعد والملخصات والمفردات والتصحيحات تُحفظ محليًا في SQLite.
- لا تُحفظ ملفات الصوت الخام.
- يحمّل البرنامج ملخصًا مناسبًا من الذاكرة عند بدء جلسة جديدة، بدل حشو كل المحادثات القديمة داخل الـ prompt.
- تحليل التعلّم التلقائي يستخدم طلبًا نصيًا منفصلًا إلى Gemini Flash في الخلفية؛ قد يستهلك حصة API إضافية. يرسل النص المتعرف عليه من كلام المستخدم ورد المساعد لهذا التحليل. لتعطيله، غيّر ENABLE_AI_MEMORY_ANALYSIS إلى False في voice_test.py؛ ستظل نصوص المحادثات محفوظة محليًا، لكن لن تستخرج مفردات وتصحيحات وملخصات جديدة تلقائيًا.
- تجنب قول كلمات المرور ومفاتيح API والمعلومات السرية للمساعد. احتفظ بنسخة احتياطية من ملف قاعدة البيانات.
- الذكريات الأساسية الخاصة باتجاه المشروع وأسلوب التدريب ستُضاف تلقائيًا عند إنشاء قاعدة بيانات جديدة.
- الجلسات الصوتية التي تمت قبل تثبيت هذه النسخة لم يكن لها سجل محلي؛ لا يمكن استرجاع نصوصها تلقائيًا من هنا، لكن سياق المشروع الأساسي يبدأ محفوظًا.
