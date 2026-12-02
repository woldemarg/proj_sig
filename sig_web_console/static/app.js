/* SIG UI — the shell: state, vocabulary, the API helper, health, views' wiring (docs/08_interface.md); datasets.js, graph.js, timeline.js, chat.js and geo.js hold the surfaces. */
"use strict";

const S = { datasets: {}, hidden: new Set(), openVariants: new Set(), cy: null, hl: null, poll: null, lastReady: null, options: null, view: "graph", sphere: null, sphereSeq: 0, graphSeq: 0, regionsIn: false, regionCount: 0, nodes: [], sort: { k: "weight", asc: false }, threads: { graph: [], ads: [] }, tab: "graph", busy: false, period: null, adsSession: null, adsZones: {}, adsLast: null };
Object.defineProperty(S, "chat", { get: () => S.threads[S.tab] });  // the thread on show: the graph's questions or the ADS conversation
const STAGE_TEXT = {
  UPLOADED: "У черзі", VALIDATING: "Читання файлу", PROFILING: "Опис колонок", DISCOVERING: "Пошук сегментів",
  VALIDATING_INSIGHTS: "Перевірка інсайтів", EMBEDDING: "Індексування інсайтів", UPDATING_ONTOLOGY: "Пошук тем",
  BUILDING_GRAPH: "Побудова графа", PERSISTING: "Збереження", READY: "Готово",
};
const STAGES = Object.keys(STAGE_TEXT);  // in processing order
const TERMINAL = new Set(["READY", "FAILED", "SKIPPED", "LAYER"]);  // workspace.TERMINAL
const DECLARED = "джерело, надійність, показники, глосарій і документ";  // what a dataset's metadata digest signs: every mismatch notice names them
const ERROR_HELP = {
  no_candidates: ["Немає за чим групувати", "У таблиці немає придатних колонок, щоб групувати рядки (текстових колонок із кількома значеннями).", "Позначте колонки з кодами (ID, прапорці) у «Вважати категоріями» або розбийте числову колонку на смуги."],
  invalid_schema: ["Таблицю не можна проаналізувати", "Потрібні щонайменше одна колонка для групування, одна числова колонка і достатньо рядків.", "Перевірте файл або позначте колонки з кодами як категорії."],
  no_numeric_targets: ["Немає числових колонок", "SIG вимірює зсуви числових колонок і не знайшов жодної придатної.", "Перевірте, чи числа не збережено як текст."],
  no_viable_insights: ["Стійких знахідок немає", "Сегменти перевірено, але жоден не пройшов перевірок тесту медіани, стабільності й сили зсуву.", "Спробуйте більше рядків або інші колонки для групування."],
  ads_unavailable: ["ADS недоступний", "Сервіс ADS не відповів. Перевірте його стан угорі сторінки і спробуйте ще раз.", ""],
  ads_timeout: ["ADS не встиг відповісти", "Аналіз тривав довше за відведений час. Спробуйте вужче питання або меншу зону.", ""],
  ads_failed: ["ADS не дав звіту", "ADS прийняв запит, але не повернув звіт.", ""],
  sig_failed: ["SIG не віддав дані зони", "Не вдалося прочитати знахідки або рядки таблиць для цієї зони.", ""],
  cancelled: ["Питання скасовано", "Розмову завершено, поки ADS відповідав на питання.", ""],
  ads_busy: ["ADS ще відповідає", "Попереднє питання цієї розмови ще виконується в ADS. Дочекайтеся відповіді.", ""],
  unsupported_file: ["Файл не підтримується", "Використайте CSV, TSV або Parquet (у межах ліміту завантаження).", ""],
  unreadable_file: ["Не вдалося прочитати файл", "Розбір не вдався — перевірте роздільник і кодування.", ""],
  invalid_options: ["Параметр не прийнято", "Колонки з параметрів немає або вона не числова, значення має неправильний формат, зону мапи не вдалося прочитати, або колонка часу не читається чи дає замало періодів.", "Перевірте назви колонок і формат значень, комірки чи форму зони; для часу — колонку з датами, календарну одиницю сітки (день, тиждень, місяць, квартал — не 7D) і пояс за назвою IANA."],
  metadata_mismatch: ["Метадані змінено", `Запис датасету більше не збігається з цифровим відбитком своїх метаданих: ${DECLARED} ігноруються, а їхні зміни відхиляються.`, "Завантажте файл ще раз із потрібними метаданими."],
  representation_mismatch: ["Робочий простір несумісний", "Цей робочий простір побудовано з іншою моделлю опису інсайтів або іншими вагами.", "Скиньте робочий простір, щоб змінити модель або ваги."],
  duplicate_patterns: ["Уже завантажено", "Ці інсайти вже є в графі.", ""],
  interrupted: ["Перервано", "Обробку зупинено до завершення; нічого часткового не збережено.", "Завантажте файл ще раз."],
  chat_timeout: ["Відповіді вчасно немає.", "Граф і мовна модель не відповіли в межах ліміту часу.", "Спитайте про один датасет чи меншу зону або вимкніть пояснення, щоб отримати самі свідчення."],
};
const CHAT_TIMEOUT_S = 800;  // a little over nginx's 780 s for /api/chat/
// chat content is Ukrainian; data literals (column names, values) stay exactly as the data holds them.
// The welcome card's questions per demo dataset (by filename); any other geo dataset gets GeoMap.suggestions().
const SUGGESTIONS = {
  "retail_synthetic.csv": [
    "Чому margin нижчий для phones у US?",
    "Що пов'язано з вищим return_rate?",
    "Розкажи про margin для laptops у EU",
    "Де руйнується кореляція між discount і margin?",
  ],
  "california_housing.csv": [
    "Чому median house value нижчий у зонах INLAND?",
    "Де median_house_value вищий?",
    "Що особливого в зонах NEAR OCEAN?",
    "Де найбільше households?",
  ],
};
// The legend (index.html data-key) -> the graph elements of each entry; a sphere trace carries its entry's key as
// `meta` (sphereTraces), and the toggles (.toggle[data-key]) show or hide their entry in both views.
const MARKS = {
  anchor: 'node[kind="Attractor"]', up: 'node[kind="Pattern"][ptype != "covariance"][direction > 0]',
  down: 'node[kind="Pattern"][ptype != "covariance"][direction < 0]', cov: 'node[kind="Pattern"][ptype = "covariance"]',
  lattice: 'edge[type="SPECIALIZES"]', contrast: 'edge[type="CONTRASTS"]', sibling: 'edge[type="SIBLING"]', colocated: 'edge[type="CO_LOCATED"]',
  latent: 'edge[type="RELATED_TO"], edge[type="CO_OCCURS"]', activates: 'edge[type="ACTIVATES"]',
  schema: 'node[kind="Dimension"], node[kind="Metric"], edge[type="HAS_SCOPE"], edge[type="TARGETS"]',
  region: 'node[kind="Region"], edge[type="IN_REGION"], edge[type="PARENT_OF"]',
  temporal: 'node[kind="TemporalNode"], edge[type="PEAKED_AT"], edge[type="DROPPED_AT"], edge[type="STARTS_AT"], edge[type="ENDS_AT"], edge[type="WITHIN"]',
};
const NO_VECTORS = ["schema", "region", "temporal"];  // legend entries the sphere cannot draw
const TIME_LEVELS = ["day", "week", "month", "quarter"];  // the calendar's levels, finest first (insight_contracts.TIME_GRIDS)
const TIME_LEVEL_NAMES = { day: "день", week: "тиждень", month: "місяць", quarter: "квартал" };  // as the upload form names them
// trust (docs/06_graph_and_storage.md §6.2) and scale (docs/07_question_answering.md §7.4): their words are TERMS'
// (reliability_A…, credibility_1…, integrity_ok…, scale_…), their chip classes these
const CREDIBILITY = { 1: "ok", 2: "warn", 5: "bad", 6: "" };
const INTEGRITY = { ok: "ok", mismatch: "bad", unverified: "warn" };
// the legend's entries (index.html data-key) -> the terms whose meaning is their tooltip, then what the drawing's line says
const LEGEND_TERMS = { anchor: ["theme"], cov: ["covariance"], lattice: ["SPECIALIZES", "стрілка веде до ширшого інсайту"],
  latent: ["RELATED_TO", "CO_OCCURS", "дуга — пов'язані теми, пунктир — спільні"], contrast: ["CONTRASTS", "пунктир"], sibling: ["SIBLING", "крапки"],
  colocated: ["CO_LOCATED", "пунктир"], activates: ["ACTIVATES", "пунктир — слабка належність: лише для охоплення, пошук нею не йде"],
  region: ["region", "IN_REGION", "PARENT_OF", "пунктир — у регіоні, стрілка — до ширшого регіону"], schema: ["HAS_SCOPE", "TARGETS"],
  temporal: ["temporal_hub", "PEAKED_AT", "DROPPED_AT", "STARTS_AT", "ENDS_AT", "WITHIN",
    "стрілка — до періоду піку, пунктирна — спаду; тонка лінія — початок ядра, крапки — кінець; коричнева стрілка — до ширшого періоду"],
  seed: ["role_seed"], cross: ["transversal_only"] };
// The terms the console names, from insight_contracts/wording.py (tests/test_wording.py keeps the two equal): key ->
// [name, meaning]; a relation's key is its edge type, "<TYPE> (in)" incoming, its name labelling the other end.
const TERMS = {
  "insight": ["інсайт", "перевірена знахідка: частина даних, у якій метрика або зв'язок двох метрик помітно інші, ніж у всіх даних"],
  "theme": ["тема", "картина, що повторюється в інсайтах з різних частин даних, наприклад «discount вище, margin нижче»"],
  "scope": ["де", "умови, що виділяють частину даних, про яку інсайт"],
  "metric": ["метрика", "числова колонка, зсув якої описує інсайт"],
  "sd": ["sd", "різниця медіан у робастних стандартних відхиленнях: 0,6745 · Δмедіани / MAD, зі знаком, |z| не більше 10"],
  "weight": ["сила свідчення", "від нижньої межі до 1: зважене геометричне середнє сили зсуву, стабільності, обсягу і зміни зв'язків; слабкий бік не компенсується сильним"],
  "support": ["рядки", "скільки рядків даних охоплює інсайт і яку частку всіх рядків"],
  "p_adjusted": ["скоригована p", "результат тесту медіани з поправкою на кількість перевірок; поріг відбору, а не точна ймовірність"],
  "p_context": ["нуль шару", "частка перестановок шару в межах батьківських комірок, за яких зсув не слабший за знайдений, помножена на кількість когорт зі смугою шару; інсайт зі смугою шару допущено, лише коли вона не більша за поріг відбору: розклад шару всередині батька зсуву не відтворює"],
  "context_confounded": ["пояснюється фоном зони", "когорти зі смугою шару, чий зсув відтворює перестановка шару в межах батьківських комірок: збіг дає спільна щільність, а не сам шар"],
  "context_family": ["замало свідчень після поправки", "когорти зі смугою шару, чий зсув перестановка шару відтворює рідко, але не досить рідко після поправки на кількість когорт шару, перевірених у прогоні"],
  "layer_time": ["час шару", "коли сталися події контекстного шару порівняно з періодом базового; без вирівнювання шар із подіями читається як незмінний за весь свій період"],
  "outside_cross_type": ["без умови шару", "знахідки прогону зв'язку шарів без смуги шару: це знахідки самого базового шару, вони лишаються на його власних рівнях"],
  "base_layer": ["базовий шар", "набір подій, чиї метрики й склад аналізуємо"],
  "context_layer": ["контекстний шар", "точки іншого набору як умова для подій базового шару: скільки їх у комірці й поруч; сам шар не аналізується"],
  "layer_link": ["зв'язок шарів", "прогін базового шару з одним контекстним: чи інші події там, де багато точок шару"],
  "more_events": ["більше подій", "подій обраного типу в комірці більше, ніж у типовій комірці мапи — на одну комірку, без поділу на площу"],
  "other_mix": ["інший склад", "частка типу серед подій комірки інша, ніж у типовій комірці мапи"],
  "exploratory": ["дослідницька знахідка", "знайдено й перевірено на цих самих даних; на іншому періоді чи наборі не відтворювали"],
  "insufficient_data": ["замало даних", "замало подій чи комірок, щоб тест мав силу: висновку немає, причина названа"],
  "same_places": ["також у тих самих місцях", "інсайти інших контекстних шарів того самого базового, чиї місця перекриваються чи межують; спільна дія шарів не перевірялась"],
  "per_event": ["з вагою подій", "частку перевірено з вагою подій кожної комірки; шукали — по комірках"],
  "zone_baseline": ["відносно своєї зони", "кожна метрика — відносно медіани своєї батьківської комірки, а не всієї мапи"],
  "stability": ["стабільність", "1 − min(CV, 0,9), де CV — коефіцієнт варіації суми |z| головних зсувів на 20 бутстреп-вибірках; від 0,1 до 1, 0 коли зсуву немає; ближче до 1 — менше коливання"],
  "drivers": ["супутні чинники", "колонки, чиї значення в цій частині даних розподілені помітно інакше (тест хі-квадрат); вони можуть пояснювати зсув"],
  "covariance": ["зміна зв'язку", "кореляція двох метрик тут інша, ніж у всіх даних"],
  "aliases": ["інші умови", "інші умови, що виділяють ті самі рядки"],
  "reliability": ["надійність джерела", "як завантажувач оцінив джерело: від A (цілком надійне) до E (ненадійне); F — оцінити не можна"],
  "reliability_A": ["цілком надійне", "оцінка A надійності джерела"],
  "reliability_B": ["здебільшого надійне", "оцінка B надійності джерела"],
  "reliability_C": ["досить надійне", "оцінка C надійності джерела"],
  "reliability_D": ["переважно ненадійне", "оцінка D надійності джерела"],
  "reliability_E": ["ненадійне", "оцінка E надійності джерела"],
  "reliability_F": ["надійність не оцінено", "оцінка F: надійність джерела оцінити не можна"],
  "credibility": ["підтвердження", "чи має знахідку інше незалежне джерело; рахується з порівняння джерел, не зі статистики"],
  "credibility_1": ["підтверджено іншим джерелом", "інше джерело має ту саму знахідку в тому самому місці або з тією самою метрикою"],
  "credibility_2": ["не підтверджено", "інше джерело має події в цьому місці або ту саму метрику, але такої знахідки не має"],
  "credibility_5": ["суперечить іншому джерелу", "інше джерело показує протилежний зсув"],
  "credibility_6": ["немає іншого джерела", "жодне інше джерело цього не охоплює, тож перевірити нема чим"],
  "integrity": ["цілісність", "чи збігаються записані числа зі своїм цифровим відбитком"],
  "integrity_ok": ["цілісність підтверджено", "числа збігаються з відбитком, записаним разом із ними"],
  "integrity_mismatch": ["цілісність порушено", "числа змінено після запису; знахідку виключено з відповідей"],
  "integrity_unverified": ["цілісність не перевірено", "записано до появи відбитків"],
  "trend": ["динаміка", "як рівень знахідки змінювався в часі, від першого до останнього виміряного періоду її датасету"],
  "trend_rising": ["зростає", "від першого до останнього виміряного періоду рівень знахідки помітно піднявся"],
  "trend_falling": ["спадає", "від першого до останнього виміряного періоду рівень знахідки помітно опустився"],
  "trend_flat": ["без змін", "за весь проміжок рівень знахідки помітно не змінився, піків і спадів у ньому немає"],
  "trend_spike": ["сплеск", "рівень знахідки повернувся туди, де був, але між тим мав пік або спад"],
  "time_current": ["зараз", "рівень знахідки в останньому виміряному періоді, після згладжування"],
  "time_unmeasured": ["не виміряно", "у жодному періоді не було досить рядків знахідки, щоб виміряти її рівень"],
  "time_faded": ["нижче порога", "в останньому виміряному періоді відхилення знахідки слабше за поріг, з якого воно вважається суттєвим"],
  "time_carrier": ["зосереджено в", "частина знахідки, рядки якої в цьому періоді змістилися найбільше порівняно з рештою знахідки — понад звичну різницю між ними"],
  "time_echo": ["як у ширшої знахідки", "ширша знахідка, що охоплює всі рядки цієї, має той самий пік чи спад у тому самому періоді: це одна подія"],
  "temporal_hub": ["період часу", "день, тиждень, місяць чи квартал, у якому знахідки мали пік або спад чи починали або закінчували своє ядро, і кожен ширший період над ним; той самий для всіх датасетів"],
  "PEAKED_AT": ["пік у періоді", "у цьому періоді рівень знахідки був помітно вищим, ніж до і після"],
  "PEAKED_AT (in)": ["пік знахідки", "знахідка, рівень якої в цьому періоді був помітно вищим, ніж до і після"],
  "DROPPED_AT": ["спад у періоді", "у цьому періоді рівень знахідки був помітно нижчим, ніж до і після"],
  "DROPPED_AT (in)": ["спад знахідки", "знахідка, рівень якої в цьому періоді був помітно нижчим, ніж до і після"],
  "time_core": ["ядро", "найкоротший проміжок послідовних періодів, у якому лежить 80 % рядків знахідки з датою: де вона живе в часі"],
  "time_active": ["діє в періоді", "знахідка, ядро якої перетинає цей період"],
  "as_of": ["станом на", "дата, від якої рахують свіжість знахідок у відповіді: остання дата даних"],
  "period": ["період", "дні, обрані на смузі періоду: у відповіді вище знахідки, виміряні в них, і найвище — з піком чи спадом у них; решта лишається нижче"],
  "STARTS_AT": ["починається в періоді", "перший період ядра знахідки"],
  "STARTS_AT (in)": ["початок ядра знахідки", "знахідка, ядро якої починається в цьому періоді"],
  "ENDS_AT": ["закінчується в періоді", "останній період ядра знахідки"],
  "ENDS_AT (in)": ["кінець ядра знахідки", "знахідка, ядро якої закінчується в цьому періоді"],
  "WITHIN": ["входить у період", "ширший період календаря, що містить цей: день у тижні, тиждень у місяці, якому належить більшість його днів, місяць у кварталі"],
  "WITHIN (in)": ["вужчий період", "період детальнішого рівня календаря всередині цього"],
  "scale_regional": ["тримається на ширшому рівні", "той самий зсув є і на ширшому рівні мапи цього завантаження"],
  "scale_scale-dependent": ["змінюється з масштабом", "на ширшому рівні мапи цього завантаження зсув протилежний"],
  "scale_not_found_coarser": ["на ширшому рівні не підтверджено", "на ширшому рівні окремої такої знахідки немає; це не означає, що вона лише місцева"],
  "scale_insufficient": ["один рівень", "ширший рівень мапи не аналізувався"],
  "role_seed": ["відповідає питанню", "знайдено прямо за словами питання"],
  "role_structural": ["пов'язана знахідка", "знайдено через вужчу, ширшу, протилежну знахідку чи знахідку в тому самому місці"],
  "role_transversal": ["через тему", "знайдено через спільну тему: та сама картина в іншій частині даних"],
  "role_vertical_up": ["ширший рівень", "та сама картина на ширшому рівні мапи"],
  "role_vertical_down": ["детальніший рівень", "та сама картина на детальнішому рівні мапи"],
  "transversal_only": ["інший сегмент", "знайдено через тему; жодної спільної умови з питанням"],
  "located": ["лише за місцем", "знайдено лише тому, що лежить у тій самій частині мапи; це не означає, що знахідки пов'язані"],
  "ACTIVATES": ["належить до теми", "інсайт — один із прикладів цієї теми"],
  "ACTIVATES (in)": ["інсайт теми", "інсайт, що є прикладом цієї теми"],
  "RELATED_TO": ["пов'язана тема", "теми, чиї інсайти найбільше схожі одна на одну за змістом; не сусідство на мапі"],
  "RELATED_TO (in)": ["пов'язана тема", "теми, чиї інсайти найбільше схожі одна на одну за змістом; не сусідство на мапі"],
  "CO_OCCURS": ["спільна тема", "теми, що мають спільні інсайти"],
  "CO_OCCURS (in)": ["спільна тема", "теми, що мають спільні інсайти"],
  "SPECIALIZES": ["ширший інсайт", "ширша знахідка, частина якої — ця: ті самі умови без однієї"],
  "SPECIALIZES (in)": ["вужчий інсайт", "вужча частина цієї знахідки: її умови і ще одна"],
  "CONTRASTS": ["протилежний зсув", "частини даних перетинаються, а зсув у них протилежний"],
  "CONTRASTS (in)": ["протилежний зсув", "частини даних перетинаються, а зсув у них протилежний"],
  "SIBLING": ["сусідній варіант", "та сама ширша частина даних, інше значення однієї колонки"],
  "SIBLING (in)": ["сусідній варіант", "та сама ширша частина даних, інше значення однієї колонки"],
  "CO_LOCATED": ["те саме місце", "на мапі в тому самому місці; це не означає, що знахідки пов'язані"],
  "CO_LOCATED (in)": ["те саме місце", "на мапі в тому самому місці; це не означає, що знахідки пов'язані"],
  "IN_REGION": ["у регіоні", "регіон мапи, де лежить інсайт"],
  "IN_REGION (in)": ["інсайт у регіоні", "інсайт, що лежить у цьому регіоні"],
  "PARENT_OF": ["ширший регіон", "регіон ширшого рівня мапи, що містить цей"],
  "PARENT_OF (in)": ["вужчий регіон", "регіон детальнішого рівня всередині цього"],
  "HAS_SCOPE": ["колонка умови", "колонка, за якою виділено частину даних"],
  "HAS_SCOPE (in)": ["інсайт за колонкою", "інсайт, умови якого використовують цю колонку"],
  "TARGETS": ["метрика інсайту", "метрика, зсув якої описує інсайт"],
  "TARGETS (in)": ["інсайт про метрику", "інсайт, що описує зсув цієї метрики"],
  "cell": ["комірка", "шестикутна клітинка мапи; детальніший рівень — менші комірки"],
  "region": ["регіон", "комірка ширшого рівня мапи, що об'єднує детальніші"],
  "zone": ["зона", "виділена вами ділянка мапи, про яку питаєте"],
  "fit_inside": ["у виділеній зоні", "майже всі події інсайту (від 80%) лежать у зоні, а поза нею їх помітно менше, ніж за часткою зони на мапі; не випадковий збіг (біноміальний тест)"],
  "fit_concentrated": ["густіше у виділеній зоні", "частина подій інсайту лежить у зоні, і там їх щонайменше в 1,5 раза більше, ніж очікувано за часткою зони на мапі; не випадковий збіг (біноміальний тест)"],
  "fit_map-wide": ["як по всій мапі", "події інсайту трапляються в зоні приблизно так само часто, як на всій мапі: це не особливість зони"],
  "fit_few": ["замало подій у зоні", "у зоні є події інсайту, але їх замало, щоб судити, чи він тут частіший, ніж деінде"],
  "fit_elsewhere": ["переважно в інших місцях", "у зоні подій інсайту помітно менше, ніж очікувано за часткою зони на мапі: він описує інші місця"],
  "fit_outside": ["поза виділеною зоною", "у зоні немає жодної події інсайту"],
  "segment": ["сегмент", "частина таблиці, виділена умовами"],
  "points": ["події", "точки з файлу, що потрапили в комірки інсайту"],
  "cells_extent": ["комірки", "комірки мапи, з яких складається інсайт на своєму рівні"],
  "cells_events": ["комірки подій", "комірки цього рівня, що тримають події інсайту, знайденого на іншому рівні"],
  "cells_in_view": ["комірки у вікні", "комірки у вікні мапи, де є події інсайту"],
  "window_lift": ["частота у вікні", "у скільки разів частіше події інсайту трапляються у вікні мапи (комірки з центром у рамці), ніж очікувано за його часткою на всій мапі; згладжено 30 подіями"],
  "place_lift": ["частота в регіоні", "у скільки разів частіше події інсайту трапляються в цьому регіоні, ніж очікувано за часткою регіону на всій мапі"],
  "compactness": ["суцільність", "частка зв'язків сусідства (кільце 1) між комірками інсайту, що лишаються всередині нього: 1 — суцільний блок, 0 — розкидані комірки"],
  "n_eff": ["ефективний обсяг", "ефективний обсяг для тесту медіани (з вагою подій — обсяг Кіша: події за їхньою вагою, не комірки): кількість комірок з непорожнім значенням метрики, зменшена за схожістю сусідніх комірок (Moran's I > 0)"],
  "moran_i": ["схожість сусідів", "наскільки сусідні комірки інсайту схожі за метрикою (Moran's I): більше 0 — схожі, 0 і менше — ні"],
  "sac": ["поправка на сусідство", "скільки перевірених знахідок значущі без поправки → з поправкою на схожість сусідніх комірок (просторову автокореляцію)"],
  "mass": ["вага теми", "сума сил свідчення її інсайтів"],
  "evidence_mass": ["вага з відповідністю", "сума сил свідчення її інсайтів, кожна помножена на те, наскільки інсайт відповідає темі"],
  "dispersion": ["розкид", "наскільки інсайти теми відрізняються від неї: 0 — усі однакові"],
  "weight_effect": ["множник зсуву", "множник сили свідчення від величини зсуву, від 0 до 1"],
  "weight_support": ["множник обсягу", "корисність обсягу, поділена на її найбільше можливе значення, від 0 до 1"],
  "weight_emm": ["множник зміни зв'язків", "бонус за зміну кореляцій, від 0,5 до 1: ніколи не обнуляє силу свідчення"],
  "sd_score": ["оцінка зсуву", "сума зсувів головних метрик з поправкою на стабільність"],
  "emm_score": ["оцінка зміни зв'язків", "середньоквадратична зміна рангових кореляцій між метриками, зменшена для малих частин даних"],
  "volume_utility": ["корисність обсягу", "√p · (1 − p) для частки рядків p: найбільша, коли інсайт охоплює третину даних"]
};
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const levelName = (level) => (level === "table" ? "таблиця" : String(level).replace(/^res /, "рівень "));  // the server's level codes, as shown
const word = (key) => (TERMS[key] || [key])[0];  // a term's name; an unknown key reads as itself
// a term as the console names it, its meaning in the tooltip: the one writer of the dictionary's tooltips (docs/08_interface.md §8.5)
const term = (key) => (TERMS[key] ? `<span class="term" title="${esc(TERMS[key][1])}">${esc(TERMS[key][0])}</span>` : esc(key));
const reached = (it) => (it.located ? "located" : `role_${it.role}`);  // how an answer reached an item: by location alone, else its role (docs/07 §7.4)
const cred = (level) => [CREDIBILITY[level] ?? "warn", TERMS[`credibility_${level}`] ? word(`credibility_${level}`) : "не оцінено"];
const RELATION = { overlaps: "ділянки з сусідніми комірками перетинаються", adjacent: "ділянки торкаються", same_region: "той самий регіон, ділянки окремо" };
const LEGEND = { ...MARKS, seed: ".hl-seed", ev: ".hl-evidence", cross: ".hl-cross", path: ".hl-edge, .hl-anchor" };  // + the answer's marks

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (x, d = 2) => (x === null || x === undefined || Number.isNaN(Number(x))) ? "–" : Number(x).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: 0 });
const signed = (x, d = 2) => (x > 0 ? "+" : "") + num(x, d);
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
// a layer link's insights (docs/08_interface.md §8.2): one colour per context layer, from its run's dataset (cross_layers)
const allLayers = () => [...new Set(Object.values(S.datasets).flatMap((d) => d.cross_layers || []))].sort();
const layersOf = (datasetId) => S.datasets[datasetId]?.cross_layers || [];
const layerVar = (name) => `--layer-${(allLayers().indexOf(name) % 4) + 1}`;  // a palette of its own, the place by the layers' names
const layerColor = (name) => cssVar(layerVar(name));  // read when painted
const layerChip = (datasetId) => layersOf(datasetId).map((l) => `<span class="tag layer" style="--lc:var(${layerVar(l)})" title="${esc(TERMS.layer_link[1])}">${esc(word("context_layer"))}: ${esc(layerName(l))}</span>`).join("");
const human = (s) => String(s || "").replace(/_/g, " ");
const PLURAL = new Intl.PluralRules("uk");
const form = (n, one, few, many) => ({ one, few }[PLURAL.select(n)] ?? many);  // 1 / 2–4 / 5+
const plural = (n, one, few, many) => `${num(n, 0)} ${form(n, one, few, many)}`;
const on = (root, selector, fn) =>  // one click listener on a container for every ``selector`` its renders produce
  root.addEventListener("click", (e) => { const el = e.target.closest(selector); if (el && root.contains(el)) fn(el, e); });
const chip = (cls, text, title = "") => `<span class="chip ${cls}"${title ? ` title="${esc(title)}"` : ""}>${esc(text)}</span>`;
const dev = (html) => html.replace(/^<(\w+)/, "<$1 data-dev");  // one element the developer mode alone shows
const KEYED = '[role="button"]:not(button), tr[data-id], th[data-k]';  // clickable without being buttons: tabindex 0
const MOTION = matchMedia("(prefers-reduced-motion: reduce)");
const calm = () => MOTION.matches;  // no camera flights or pulses then
const nbRow = (id, text, note = "") => `<div class="nb" data-id="${esc(id)}" tabindex="0" role="button"><span>${esc(text)}</span><span class="muted">${esc(note)}</span></div>`;
const picture = (r) => `${plural(r.patterns, "інсайт", "інсайти", "інсайтів")} · ${plural(r.datasets, "датасет", "датасети", "датасетів")} · ${plural(r.themes, "тема", "теми", "тем")}`;  // what a region holds

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(typeof body.detail === "string" ? body.detail : body.detail ? JSON.stringify(body.detail) : res.statusText), { status: res.status, code: body.code });
  return body;
}

// health

const CPU_HINT = "Модель опису інсайтів працює на CPU: завантаження повільніші. На Mac запустіть сервіс графа на хості, де він бере GPU (MPS; README, Mac: GPU); з GPU NVIDIA запускайте стек із compose.gpu.yaml.";

async function refreshHealth() {
  try {
    const [h, chat, ads] = await Promise.all([api("/api/health"), api("/api/chat/health").catch(() => ({})), api("/api/ads/health").catch(() => null)]);
    S.ads = Boolean(ads && ads.ok);  // whether a zone's question can go to ADS
    // ponytail: no answer reads as a stack without ADS until the bridge answers once on this page; a page opened while it is down says вимкнено
    S.adsSeen ||= Boolean(ads);
    syncTabs();
    const [adsCls, adsTxt, adsWhy] = ads?.ok ? ["ok", "ADS активний", "ADS готовий: зону на мапі можна спитати в ADS"]
      : S.adsSeen ? ["bad", "ADS недоступний", `Не відповідає: ${ads ? [!ads.ads.reachable && "ADS", !ads.llm.reachable && "його LLM-шлюз"].filter(Boolean).join(", ") : "міст до ADS"}`]
      : ["", "ADS вимкнено", "Стек запущено без ADS (compose.ads.yaml)"];  // not opt: shown at any width, as the person needs it
    S.adsTitle = `${adsTxt}. ${adsWhy}`;  // the zone's ADS button says the same when it is off
    const llm = chat.llm || {};
    const llmCls = llm.reachable ? (llm.model_available ? "ok" : "warn") : "bad";
    const model = String(llm.model || "LLM").split("/").pop();
    const llmTxt = llm.reachable ? (llm.model_available ? model : `${model}: моделі немає`) : `${model} недоступна`;
    const cpu = h.embedding_device === "cpu";  // amber: on a Mac, Docker sees no GPU (README, Mac: GPU)
    const emb = h.embedding ? `${String(h.embedding.model_id).split("/").pop()} · ${h.embedding_device}` : `модель · ${h.embedding_device}`;
    $("health").innerHTML =
      `<span class="pill ${llmCls}" title="Мовна модель · ${esc(llm.base_url || "")}"${llmCls === "ok" ? " data-dev" : ""}><i class="dot"></i>${esc(llmTxt)}</span>` +  // the person sees it only when it fails
      `<span class="pill ${adsCls}" id="ads-pill" title="${esc(adsWhy)}"><i class="dot"></i>${adsTxt}</span>` +
      `<span class="pill ${h.neo4j.enabled ? "ok" : ""} opt" title="Дзеркало графа в Neo4j" data-dev><i class="dot"></i>${h.neo4j.enabled ? "Neo4j " + esc(h.neo4j.database) : "Neo4j вимкнено"}</span>` +
      `<span class="pill ${cpu ? "warn " : ""}opt" title="${cpu ? CPU_HINT : "Модель опису інсайтів і пристрій"}" data-dev><i class="dot"></i>${esc(emb)}</span>`;
    $("llm-label").textContent = `пояснення ${model}`;
    $("reset-btn").hidden = !h.problem;  // a degraded workspace: only a reset makes it usable again
    if (h.problem) setUploadMsg(`Робочим простором користуватися не можна: ${h.problem}`, true);
  } catch (e) { $("health").innerHTML = `<span class="pill bad"><i class="dot"></i>Сервер недоступний</span>`; }
}

function setLegend(show) {
  $("legend").hidden = !show;
  $("legend-btn").setAttribute("aria-pressed", String(show));
  try { localStorage.setItem("sig-legend", show ? "on" : "off"); } catch (e) { /* private mode */ }
  if (S.cy) S.cy.resize();
}

// the developer mode (docs/08_interface.md §8.2): the graph, the sphere and the technical fields behind one switch
const firstView = () => ($("map-tab").hidden ? "table" : "map");  // the map for geo data, else the insights
const isDev = () => document.body.classList.contains("dev");
// the person's one chat: ADS on a stack with it (answered once on this page, not flipping with each health read) and a map to draw zones on, else the graph's
const personTab = () => ((S.adsSeen && !$("map-tab").hidden) || S.threads.ads.length ? "ads" : "graph");
function setDev(on) {
  document.body.classList.toggle("dev", on);
  $("dev-btn").setAttribute("aria-pressed", String(on));
  try { localStorage.setItem("sig-dev", on ? "on" : "off"); } catch (e) { /* private mode */ }
  if (!on && ["graph", "sphere", "time"].includes(S.view)) setView(firstView());
  syncTabs();
  if (!on) $("use-llm").checked = true;  // the switch is the developer's: the person always gets the explanation
}

function initResize() {
  /* drag the border of the datasets rail or of the chat; widths are remembered, a double-click resets */
  const app = document.querySelector(".app");
  try { for (const col of ["rail", "chat"]) { const w = localStorage.getItem(`sig-${col}-w`); if (w) app.style.setProperty(`--${col}-w`, w); } } catch (e) { /* private mode */ }
  document.querySelectorAll(".col-resize").forEach((h) => {
    const col = h.dataset.col, other = document.querySelector(col === "rail" ? ".chat" : ".rail");
    const save = () => { try { localStorage.setItem(`sig-${col}-w`, app.style.getPropertyValue(`--${col}-w`)); } catch (e) { /* private mode */ } };
    h.addEventListener("pointerdown", (e) => {
      e.preventDefault(); h.setPointerCapture(e.pointerId); h.classList.add("on"); document.body.classList.add("resizing");
      const box = app.getBoundingClientRect(), max = box.width - other.getBoundingClientRect().width - 380;
      const move = (ev) => {
        const w = col === "rail" ? ev.clientX - box.left : box.right - ev.clientX;
        app.style.setProperty(`--${col}-w`, `${Math.round(Math.min(Math.max(w, col === "rail" ? 220 : 300), max))}px`);
        if (S.cy) S.cy.resize();
      };
      const up = () => {
        h.classList.remove("on"); document.body.classList.remove("resizing");
        h.removeEventListener("pointermove", move); h.removeEventListener("pointerup", up); save();
      };
      h.addEventListener("pointermove", move); h.addEventListener("pointerup", up);
    });
    h.addEventListener("dblclick", () => { app.style.removeProperty(`--${col}-w`); save(); if (S.cy) S.cy.resize(); });
  });
}

// wiring
function clearAnswer() {
  /* the one "clear the answer" action: its highlight in the graph and on the sphere, the map's focus and evidence */
  S.hl = null; clearHighlight(); $("clear-btn").hidden = true; renderSphere(); GeoMap.clear();
}

function pickDataset(id) {
  /* the rail's filter: one dataset, or every one for "" */
  if ($("dataset-filter").value === id) return;
  $("dataset-filter").value = id; refreshBatches();
}

function syncTabs() {
  /* the chat's tabs: the developer's both (ADS once it answers or holds a conversation), the person's one chat */
  const shown = isDev() ? ["graph", ...(S.adsSeen || S.threads.ads.length ? ["ads"] : [])] : [personTab()];
  document.querySelectorAll(".chat-tabs button").forEach((b) => { b.hidden = !shown.includes(b.dataset.tab); });
  if (!shown.includes(S.tab)) showTab(shown[0]);
}

function showTab(tab) {
  /* the thread on show: the graph's questions or the ADS conversation; the person sees only theirs */
  if (!isDev() && tab !== personTab()) return;
  S.tab = tab;
  document.querySelectorAll(".chat-tabs button").forEach((b) => { b.classList.toggle("active", b.dataset.tab === tab); b.setAttribute("aria-selected", String(b.dataset.tab === tab)); });
  $("question").placeholder = tab === "graph" ? "Спитайте про метрику, сегмент чи закономірність…" : S.adsLast ? "Уточніть питання до ADS…" : "Спитайте ADS про зони на мапі…";
  renderThread(); autosize();
}

function newChat() {
  /* the thread on show starts again: the graph's pending questions aborted, or the ADS conversation's session closed (a
     question still running is cancelled, and askAds cancels one whose job it learns only now) */
  if (S.tab === "ads") {
    for (const t of S.threads.ads) if (t.jobId && !["done", "error"].includes(t.ads.stage)) api(`/api/ads/jobs/${t.jobId}/cancel`, { method: "POST" }).catch(() => {});
    if (S.adsSession) api(`/api/ads/sessions/${S.adsSession}/close`, { method: "POST" }).catch(() => {});  // best effort: ADS keeps no table of it
    Object.assign(S, { adsSession: null, adsZones: {}, adsLast: null });
  } else {
    S.chat.forEach((t) => t.ctl && t.ctl.abort("new chat"));
    clearAnswer();
  }
  S.threads[S.tab] = [];
  syncTabs(); showTab(S.tab);
}

function timeAsked(box, field) {
  /* a date switch and its column field, the form's and the add-layer dialog's: off sends none, an empty field
     ``auto`` (the column picked by its values, docs/02_discovery.md §2.10), a typed name that column */
  return box.checked ? field.value.trim() || "auto" : "";
}

function init() {
  document.querySelectorAll(".key[data-key]").forEach((el) => {  // the legend's tooltips: the terms' meanings
    const keys = LEGEND_TERMS[el.dataset.key];
    if (keys) el.title = keys.map((k) => (TERMS[k] ? `${word(k)}: ${TERMS[k][1]}` : k)).join("\n");
  });
  // upload and a layer's file: click or drop
  $("file").addEventListener("change", () => {  // a file of one's own replaces a chosen shipped dataset
    const f = $("file").files[0];
    if (f) { if ($("sample").value) fillOptions(); $("sample").value = ""; $("sample-hint").textContent = ""; fileRole(f).then((r) => setRole(r)); } else setRole("");
    $("file-name").textContent = f ? f.name : ""; $("upload-btn").disabled = !f;
  });
  [[$("drop"), $("file")], [$("link-drop"), $("link-file")]].forEach(([drop, input]) => {
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length && !input.disabled) { input.files = e.dataTransfer.files; input.dispatchEvent(new Event("change")); } });
  });
  $("geo").addEventListener("input", () => { syncTable(); mirrorUser(); });
  $("geo-user").addEventListener("input", () => { $("geo").value = $("geo-user").value; syncTable(); });
  $("time").addEventListener("input", mirrorUser);
  const askTime = () => { $("time").value = timeAsked($("use-time"), $("time-user")); };  // unticked: the typed column kept for a tick back
  $("time-user").addEventListener("input", askTime); $("use-time").addEventListener("change", askTime);
  window.addEventListener("pageshow", syncTable);  // a value the browser restored fires no input
  $("upload-form").addEventListener("submit", (e) => { e.preventDefault(); upload(); });
  $("roles").addEventListener("change", (e) => setRole(e.target.value));  // a set locked to a layer has no other card to change to
  // the shipped datasets (data/demo/datasets.json): one chosen fills the form with the options it is meant to be read with
  api("/api/demo/datasets").then((list) => {
    S.samples = Object.fromEntries(list.map((d) => [d.key, d]));
    $("sample").insertAdjacentHTML("beforeend", list.map(sampleItem).join(""));  // every shipped set: its role proposed when picked
    refreshBatches();  // the rail names the shipped sets by their titles
  }).catch(() => {});  // no list: the form still takes a file
  $("sample").addEventListener("change", () => {
    const d = (S.samples || {})[$("sample").value];
    $("sample-hint").textContent = d ? `${d.description} ${d.span ? `${d.span[0]} — ${d.span[1]}. ` : ""}Ліцензія: ${d.license}.` : "";
    if (!d) { fillOptions(); $("file-name").textContent = ""; $("upload-btn").disabled = true; setRole(""); return; }  // the list emptied by hand: the set's fields go with it
    $("file").value = ""; $("file-name").textContent = d.file;
    const o = d.options || {};
    fillOptions(o);
    setRole(d.context_only ? "layer" : o.geo ? "events" : "table", !!d.context_only);  // a set meant only as a layer mines nothing
    $("upload-btn").disabled = false;
  });
  $("reset-btn").addEventListener("click", async () => {
    if (!confirm("Скинути робочий простір?\n\nУсі датасети, інсайти й теми буде видалено; дані доведеться завантажити знову.")) return;
    try { await api("/api/reset", { method: "POST" }); setUploadMsg("Робочий простір скинуто."); } catch (err) { setUploadMsg(err.message, true); }
    S.lastReady = null; refreshBatches(); refreshHealth();
  });
  // canvas
  document.querySelectorAll("#view-switch button").forEach((b) => b.addEventListener("click", () => { S.picked = true; setView(b.dataset.view); }));
  $("dev-btn").addEventListener("click", () => setDev(!isDev()));
  document.querySelectorAll(".toggle[data-key]").forEach((b) => b.addEventListener("click", () => {
    b.classList.toggle("on");
    if (b.dataset.key === "region") return toggleRegions();
    applyVisibility(); highlight(S.hl);
  }));
  $("layout").addEventListener("change", () => { applyVisibility(); runLayout(); });
  $("dataset-filter").addEventListener("change", () => refreshBatches());  // the filter is part of its key
  $("fit-btn").addEventListener("click", () => {
    const gd = S.view === "sphere" && sphereDiv();
    if (gd) Plotly.relayout(gd, { "scene.camera.eye": { x: 1.1, y: 1.1, z: 1.1 }, "scene.camera.center": { x: 0, y: 0, z: 0 } });
    else if (S.cy) S.cy.fit(S.cy.elements(":visible"), 40);
  });
  document.querySelectorAll("#legend .key[data-key]").forEach((k) => {
    if (!k.matches("button")) k.tabIndex = 0;  // a plain key is reached by Tab too: its spotlight on focus
    for (const [on_, off] of [["mouseenter", "mouseleave"], ["focus", "blur"]]) {
      k.addEventListener(on_, () => spotlight(k.dataset.key));
      k.addEventListener(off, () => spotlight(null));
    }
  });
  $("legend-btn").addEventListener("click", () => setLegend($("legend").hidden));
  $("clear-btn").addEventListener("click", clearAnswer);
  $("drawer-close").addEventListener("click", closeDrawer);
  $("table-search").addEventListener("input", renderTable);
  document.querySelectorAll("#ins-table th").forEach((th) => th.addEventListener("click", () => {
    S.sort = { k: th.dataset.k, asc: S.sort.k === th.dataset.k ? !S.sort.asc : false }; renderTable();
  }));
  // what the views render, clicked: bound once on their containers, so a render only writes HTML
  const thread = $("thread");
  on(thread, ".chip-q", (c) => ask(c.textContent));
  on(thread, ".ask-cancel", (el) => turnOf(el).ctl.abort("cancel"));
  on(thread, "a.cite", (a) => reveal(a.dataset.pid));
  on(thread, ".ev", (el) => { const turn = turnOf(el), item = turn.qa.view.evidence.items[Number(el.dataset.i)]; reveal(item.pattern_id, { isolate: { turn, item, el } }); });
  on(thread, ".bot-tabs button", toggleTab);
  on(thread, ".insight-card .nb", (el) => reveal(el.dataset.id, { walk: true }));
  on(thread, ".insight-card .ic-theme", (el) => { inspect(el.dataset.id); GeoMap.openTheme(el.dataset.id); });
  on(thread, ".insight-card .ic-ask", (el) => {  // asked with its place: the cells it is drawn by on the open map, as a zone
    const d = turnOf(el).insight, cells = GeoMap.placeOf(d.node.id);
    ask(askAbout(d), cells.length ? { cells } : false);  // never with a zone selected for other questions
  });
  on(thread, ".insight-card .ic-graph", async (el) => {  // a filter on another dataset would hide its node
    const p = turnOf(el).insight.node.props, sel = $("dataset-filter");
    if (sel.value && sel.value !== p.dataset_id) { sel.value = ""; await refreshBatches(); }
    setView("graph"); reveal(p.id);
  });
  on($("batches"), ".ds-del", (el, e) => { e.stopImmediatePropagation(); deleteDataset(el.dataset.del, el.dataset.name, el.dataset.layer); });
  on($("batches"), ".ds-refused summary", (el, e) => {  // a run's refused layer cohorts, read once on the first opening
    e.stopImmediatePropagation();
    const box = el.parentElement;
    if (!box.dataset.loaded) { box.dataset.loaded = "1"; showRefusals(box).catch(() => { box.dataset.loaded = ""; }); }
  });
  on($("batches"), ".ds-link", (el, e) => { e.stopImmediatePropagation(); openLink(el.dataset.link); });
  on($("batches"), ".ds-doc", (el, e) => { e.stopImmediatePropagation(); $("doc-file").dataset.upload = el.dataset.doc; $("doc-file").click(); });
  on($("batches"), ".ds-doc-x", (el, e) => { e.stopImmediatePropagation(); setDoc(el.dataset.docClear, null); });
  $("doc-file").addEventListener("change", async () => {  // the picked document's text, then the input empty for the same file again
    const f = $("doc-file").files[0]; $("doc-file").value = "";
    if (f) setDoc($("doc-file").dataset.upload, await f.text());
  });
  on($("batches"), ".ds-hide", (el, e) => { e.stopImmediatePropagation(); hideLayer(el.dataset.hide, !!el.dataset.on); });
  $("link-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const f = $("link-file").files[0], el = $("link-opts").querySelector(".link-opt.on");
    if (f) runLink({ file: f }); else if (el) runLink(el.dataset.layer ? { layer: el.dataset.layer } : { sample: el.dataset.sample });
  });
  on($("link-opts"), ".link-opt", (el) => pickLink(el));
  $("link-file").addEventListener("change", () => { if ($("link-file").files[0]) pickLink(null); });
  $("link-cancel").addEventListener("click", () => $("link-dialog").close());
  $("link-types").addEventListener("change", (e) => { if (e.target.matches(".tp")) toggleType(e.target, $("link-counts")); });  // the types' checkboxes and the field they fill
  $("link-counts").addEventListener("input", () => syncTypes($("link-types"), $("link-counts")));
  $("link-dialog").addEventListener("click", (e) => { if (!$("link-dd").contains(e.target)) $("link-dd").open = false; });  // a click elsewhere closes the list
  $("add-btn").addEventListener("click", () => { setUploadNote(""); $("upload-dialog").showModal(); });
  $("upload-cancel").addEventListener("click", () => $("upload-dialog").close());
  $("upload-dialog").addEventListener("close", resetUpload);  // Esc too
  on($("batches"), ".ds.clickable", (el, e) => {  // a click on the row filters by it; one in its folded record does not
    if (e.target.closest(".ds-more")) return;
    pickDataset($("dataset-filter").value === el.dataset.ds ? "" : el.dataset.ds);
  });
  document.querySelector(".rail").addEventListener("click", (e) => {  // a click off the rows and controls drops the dataset
    if (!e.target.closest(".ds, .ds-src, button, a, input, summary, .msg, .col-resize")) pickDataset("");
  });
  on($("ins-table"), ".var-toggle", (el, e) => {  // a leader's variants shown or folded again, the row not opened
    e.stopImmediatePropagation();
    S.openVariants.has(el.dataset.var) ? S.openVariants.delete(el.dataset.var) : S.openVariants.add(el.dataset.var);
    renderTable();
  });
  on($("ins-table"), "tbody tr[data-id]", (tr) => inspect(tr.dataset.id));
  on($("time-body"), ".tl-row, .tl-tick", (el) => inspect(el.dataset.id));  // an insight's bar or a period on the ruler: its drawer
  on($("time-levels"), ".tl-level", (b) => Timeline.setLevel(b.dataset.level));
  on($("inspector"), ".nb", async (el) => {  // the drawer follows the row; on the map an insight is focused there when drawn, as reveal does
    const id = el.dataset.id, onMap = S.view === "map" && id.startsWith("P-");
    if (S.view === "graph" && id.startsWith("R:") && !layerState().region) {  // a region asked for: the Map regions switch goes on
      const sw = document.querySelector('.toggle[data-key="region"]');
      sw.classList.add("on"); await toggleRegions();
      if (S.cy.getElementById(id).empty()) { sw.classList.remove("on"); await toggleRegions(); }  // one this view does not draw: as it was
    }
    inspect(id, onMap && !GeoMap.has(id) ? GeoMap.offMap(id) : undefined);  // after the regions: it selects the node
    if (onMap) return GeoMap.has(id) ? GeoMap.focusPattern(id) : GeoMap.unfocus();
    focusNodes([id]);
  });
  on($("mw-body"), ".mw-th", (b) => { W.fold[b.dataset.id] = !b.parentElement.classList.contains("open"); renderWindow(); });
  on($("mw-body"), ".mw-i", (b) => (b.classList.contains("on") ? GeoMap.unfocus() : GeoMap.pick(b.dataset.pid)));  // the focused one clicked again: off
  on($("mw-body"), ".mw-all", () => { W.all = !W.all; renderWindow(); });
  // chat
  $("ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask($("question").value); });
  $("question").addEventListener("input", autosize);
  Timeline.init();
  $("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("question").value); } });
  $("new-chat").addEventListener("click", newChat);
  document.querySelectorAll(".chat-tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  document.addEventListener("keydown", (e) => {  // Enter or Space on a clickable row or link acts as a click
    if ((e.key !== "Enter" && e.key !== " ") || e.repeat || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || !e.target.matches(KEYED)) return;
    e.preventDefault(); e.target.click();
  });
  document.addEventListener("keydown", (e) => {  // Esc closes one layer a press: a polygon being drawn, the map's popup, its focus, its zone, the drawer, the picked dataset; a text field keeps its own
    if (e.key !== "Escape" || e.target.matches("textarea, input:not([type]), input[type=text], input[type=search]") || document.querySelector("dialog[open]")) return;  // a dialog closes itself
    if (!$("pb-pop").hidden) { Timeline.openPop(false); $("pb-label").focus(); return; }
    if (GeoMap.cancelDraw() || GeoMap.closePopup()) return;
    if (S.view === "map" && GeoMap.focused()) { GeoMap.unfocus(); return; }
    if (S.view === "map" && GeoMap.zones().length) { GeoMap.clearZones(); return; }
    if (!$("drawer").hidden) { closeDrawer(); return; }
    pickDataset("");
  });
  initResize();
  new ResizeObserver(([e]) => $("map-view").style.setProperty("--bottom", `${e.contentRect.height}px`)).observe(document.querySelector(".map-bottom"));  // the map's top panels end above its foot
  try { if (localStorage.getItem("sig-legend") === "off") setLegend(false); } catch (e) { /* private mode */ }
  let devOn = false;
  try { devOn = localStorage.getItem("sig-dev") === "on"; } catch (e) { /* private mode: off */ }
  setDev(devOn);
  renderThread(); refreshHealth(); refreshBatches();
  setInterval(refreshHealth, 30000);
  setInterval(() => tick(document), 1000);  // a running stage's and a pending question's time, between renders
}

document.addEventListener("DOMContentLoaded", init);
