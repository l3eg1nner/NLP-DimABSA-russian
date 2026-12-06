# Источники: SemEval-2026 Task 3 DimABSA

## Краткое описание задачи
SemEval-2026 Task 3 (DimABSA): ABSA с непрерывными оценками valence/arousal (шкала 1-9) вместо полярности. Track A (DimABSA): ST1 DimASR (регрессия VA для аспекта, метрика RMSE, меньше - лучше), ST2 DimASTE (триплеты A,O,VA) и ST3 DimASQP (квадруплеты A,C,O,VA), метрика continuous F1 (cF1). Языки/датасеты Track A: eng (rest, lap), jpn (hot, fin), rus (rest), tat (rest), ukr (rest), zho (rest, lap, fin); finance только для ST1. Русский: SemEval-2016 restaurants; татарский и украинский - машинный перевод русского с ручной коррекцией. Track B (DimStance): регрессия VA для целей стэнса (eng, deu, zho, pcm, swa). >400 участников, 112 финальных посылок, 42 статьи.

## Таблица источников
PDF статей в репозиторий не входят (папка `research/papers/` не хранится): их нужно скачать по ссылкам из таблицы. Имя файла в первой колонке — то, под которым статья упоминается в конспектах (`papers/system_PAI.pdf` и т. п.).

| файл | тип | название | авторы/команда | ссылка | место | примечание |
|---|---|---|---|---|---|---|
| papers/task_overview.pdf | overview | SemEval-2026 Task 3: Dimensional ABSA (DimABSA) | Yu, Becker, Muhammad, ... Mohammad | https://arxiv.org/abs/2604.07066 ; https://aclanthology.org/2026.semeval-1.452/ | - | Полный лидерборд в Appendix E; копия ACL: overview_acl.pdf |
| papers/dataset_dimabsa_multilingual.pdf | dataset | DimABSA: Building Multilingual and Multidomain Datasets for Dimensional ABSA | Lee, Yu, Loukachevitch, Alimova, Panchenko, ... | https://arxiv.org/abs/2601.23022 | - | 6 языков, 4 домена, 76 958 инстансов; описание rus/tat/ukr |
| papers/dataset_dimabsa_acl2026_long.pdf | dataset | То же (версия ACL 2026 main) | Lee et al. | https://aclanthology.org/2026.acl-long.1881/ | - | Вероятно дубль arXiv-версии |
| papers/dataset_dimstance.pdf | dataset | DimStance: Multilingual Datasets for Dimensional Stance Analysis | Becker et al. | https://arxiv.org/abs/2601.21483 | - | Track B (en, de, zh, pcm, sw) |
| papers/dataset_sighan2024_overview.pdf | dataset | Overview of the SIGHAN 2024 shared task for Chinese dimABSA | Lee, Yu, Wang, Liao | https://aclanthology.org/2024.sighan-1.19/ | - | Предшественник (китайский, рестораны) |
| papers/system_PAI.pdf | system | PAI at SemEval-2026 Task 3 | PAI | https://aclanthology.org/2026.semeval-1.193/ | 1-е: rus-rest ST1-3, ukr-rest ST1-3, tat-rest ST1, zho-rest ST2 | Qwen3-32B LoRA + Sinkhorn-калибровка распределения VA |
| papers/system_TeleAI.pdf | system | TeleAI at SemEval-2026 Task 3 | TeleAI | https://aclanthology.org/2026.semeval-1.233/ | 1-е: jpn-hot ST1-2, jpn-fin ST1, zho-rest ST1, zho-lap ST1; 2-е: rus ST1, ukr ST1, rus ST2, ukr ST2 | Qwen2.5-7B LoRA, единая мультиязычная модель |
| papers/system_Takoyaki.pdf | system | Takoyaki at SemEval-2026 Task 3 | Takoyaki | https://aclanthology.org/2026.semeval-1.219/ | 1-е: eng-rest/eng-lap ST2-3, tat-rest ST3 | Gemini 3.0 Pro + retrieval ICL + ансамбль |
| papers/system_PALI.pdf | system | PALI at SemEval-2026 Task 3 | PALI | https://aclanthology.org/2026.semeval-1.93/ | 1-е: jpn-hot ST3, zho-lap ST2; 2-е: eng-lap ST2, rus ST3, ukr ST3 | LoRA fine-tuning |
| papers/system_nchellwig.pdf | system | nchellwig at SemEval-2026 Task 3 | nchellwig | https://aclanthology.org/2026.semeval-1.6/ | 1-е: tat ST2; 2-е: eng-rest ST2, eng-rest ST3, eng-lap ST3 | Self-Consistent Structured Generation, LLM |
| papers/system_LogSigma.pdf | system | LogSigma at SemEval-2026 Task 3 | LogSigma | https://aclanthology.org/2026.semeval-1.165/ | 1-е: eng-rest, eng-lap ST1; Track B eng/deu/swa | Uncertainty-weighted multitask |
| papers/system_AILS-NTUA.pdf | system | AILS-NTUA at SemEval-2026 Task 3 | AILS-NTUA | https://aclanthology.org/2026.semeval-1.163/ | Track A, все подзадачи; в топ-2 нет | arXiv 2603.04933 |
| papers/system_ICT-NLP.pdf | system | ICT-NLP at SemEval-2026 Task 3 | ICT-NLP | https://aclanthology.org/2026.semeval-1.131/ | по статье: 1-е zho-rest, 2-е zho-lap, 3-е jpn-hot (ST1); строки ICT-NLP в Table 9 нет, в Table 10 (ST2) есть | arXiv 2605.10560 |
| papers/system_CYUT.pdf | system | CYUT at SemEval-2026 Task 3 | CYUT | https://aclanthology.org/2026.semeval-1.23/ | 1-е pcm-pol (Track B) | Qwen2-7B LoRA, VA-геометрия |
| papers/system_NYCU.pdf | system | NYCU Speech Lab at SemEval-2026 Task 3 | NYCU Speech Lab | https://aclanthology.org/2026.semeval-1.203/ | 1-е zho-lap/zho-rest ST3 | Ансамбль |
| papers/system_ALPS-Lab.pdf | system | ALPS-Lab at SemEval-2026 Task 3 | ALPS-Lab | https://aclanthology.org/2026.semeval-1.212/ | по статье примерно 6-е; ST3: rus 0.5042 (5-е), ukr 0.5163 (3-е) | Генеративный LLM |
| papers/system_TeamLasse.pdf | system | TeamLasse at SemEval-2026 Task 3 | TeamLasse | https://aclanthology.org/2026.semeval-1.273/ | ST2: jpn-hot 0.5694 (2-е), rus 0.5253 (8-е); ST3 rus 0.4991 (6-е) | Гибрид генеративный-дискриминативный |
| papers/system_ssurface3.pdf | system | ssurface3 (Skoltech, Frolov, Rykov) at SemEval-2026 Task 3 | ssurface3 (Skoltech, Frolov, Rykov) | https://aclanthology.org/2026.semeval-1.365/ | ST1: rus 1.7572, ниже среднего (1.5471) | Русско-ориентированная команда |
| papers/system_TheClassics.pdf | system | The Classics (HSE, Alshawi) at SemEval-2026 Task 3 | The Classics (HSE, Alshawi) | https://aclanthology.org/2026.semeval-1.334/ | ST1 rus 1.6390, eng-rest 1.2324 | Российская команда |
| papers/system_Habib.pdf | system | Habib University at SemEval-2026 Task 3 | Habib University | https://aclanthology.org/2026.semeval-1.428/ | ST1 rus 1.4344, tat 1.6041 (2-е) |  |
| papers/system_HUS-NLP-VNU.pdf | system | HUS@NLP-VNU at SemEval-2026 Task 3 | HUS@NLP-VNU | https://aclanthology.org/2026.semeval-1.278/ | 1-е zho-fin ST1; rus ST1 1.3075 |  |
| papers/system_BertKittens.pdf | system | Bert Kittens at SemEval-2026 Task 3 | Bert Kittens | https://aclanthology.org/2026.semeval-1.380/ | ST1 eng-rest 2-е | BERT/DeBERTa ансамбли |
| papers/system_SokraTUM.pdf | system | SokraTUM at SemEval-2026 Task 3 | SokraTUM | https://aclanthology.org/2026.semeval-1.241/ | eng: ST2 0.6326/0.5635, ST3 0.5612/0.2512 (rest/lap); в топ-2 нет |  |
| papers/system_NTNU-SMIL.pdf | system | NTNU-SMIL at SemEval-2026 Task 3 | NTNU-SMIL | https://aclanthology.org/2026.semeval-1.3/ | Track B 2-е deu/zho |  |
| papers/system_YangS.pdf | system | YangS_team at SemEval-2026 Task 3 | YangS_team | https://aclanthology.org/2026.semeval-1.199/ | 1-е zho-env (Track B) |  |
| papers/system_DUTH.pdf | system | DUTH at SemEval-2026 Task 3 | DUTH | https://aclanthology.org/2026.semeval-1.85/ | Table 9: 1.5924 (одно значение); Table 12: eng-env 2.1964 |  |
| papers/system_CLRG.pdf | system | CLRG at SemEval-2026 Task 3 | CLRG | https://aclanthology.org/2026.semeval-1.404/ | Track B (eng-env RMSE 2.0654 в Table 12) |  |
| papers/system_hllwan.pdf | system | hllwan at SemEval-2026 Task 3 | hllwan | https://aclanthology.org/2026.semeval-1.157/ | Track B 2-е eng-env |  |
| papers/system_PUEB.pdf | system | PUEB-DimASR at SemEval-2026 Task 3 | PUEB-DimASR | https://aclanthology.org/2026.semeval-1.53/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_RPI.pdf | system | RPI Team at SemEval-2026 Task 3 | RPI Team | https://aclanthology.org/2026.semeval-1.403/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_SCUZANE.pdf | system | SCUZANE at SemEval-2026 Task 3 | SCUZANE | https://aclanthology.org/2026.semeval-1.251/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_NCL-BU.pdf | system | NCL-BU at SemEval-2026 Task 3 | NCL-BU | https://aclanthology.org/2026.semeval-1.240/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_kevinyu66.pdf | system | kevinyu66 at SemEval-2026 Task 3 | kevinyu66 | https://aclanthology.org/2026.semeval-1.16/ | ST2: rus 0.5117, eng-rest 0.6707 |  |
| papers/system_BOBW.pdf | system | Team BOBW at SemEval-2026 Task 3 | Team BOBW | https://aclanthology.org/2026.semeval-1.179/ | ST3: eng-rest 0.5317, eng-lap 0.2317 |  |
| papers/system_YNU-ABSA.pdf | system | YNU-ABSA at SemEval-2026 Task 3 | YNU-ABSA | https://aclanthology.org/2026.semeval-1.150/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_QuadAI.pdf | system | QuadAI at SemEval-2026 Task 3 | QuadAI | https://aclanthology.org/2026.semeval-1.11/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_SRCB.pdf | system | SRCB at SemEval-2026 Task 3 | SRCB | https://aclanthology.org/2026.semeval-1.42/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_SCUMesclab.pdf | system | SCU_Mesclab at SemEval-2026 Task 3 | SCU_Mesclab | https://aclanthology.org/2026.semeval-1.192/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_Scmhl5.pdf | system | Scmhl5 at SemEval-2026 Task 3 | Scmhl5 | https://aclanthology.org/2026.semeval-1.222/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_DualAxis.pdf | system | DualAxis AI at SemEval-2026 Task 3 | DualAxis AI | https://aclanthology.org/2026.semeval-1.82/ | нет в таблицах |  |
| papers/system_UNF-BMI.pdf | system | UNF-BMI at SemEval-2026 Task 3 | UNF-BMI | https://aclanthology.org/2026.semeval-1.321/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_looploop.pdf | system | looploop at SemEval-2026 Task 3 | looploop | https://aclanthology.org/2026.semeval-1.196/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_kirito.pdf | system | kirito at SemEval-2026 Task 3 | kirito | https://aclanthology.org/2026.semeval-1.125/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_hdharpure.pdf | system | hdharpure at SemEval-2026 Task 3 | hdharpure | https://aclanthology.org/2026.semeval-1.281/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_PixelPhantoms.pdf | system | Pixel Phantoms at SemEval-2026 Task 3 | Pixel Phantoms | https://aclanthology.org/2026.semeval-1.112/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_PICT.pdf | system | PICT at SemEval-2026 Task 3 | PICT | https://aclanthology.org/2026.semeval-1.44/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_VYN.pdf | system | Team VYN at SemEval-2026 Task 3 | Team VYN | https://aclanthology.org/2026.semeval-1.223/ | см. Tables 9–11 статьи-обзора |  |
| papers/system_faisalm3at.pdf | system | faisalm3at at SemEval-2026 Task 3 | faisalm3at | https://aclanthology.org/2026.semeval-1.35/ | нет в таблицах |  |
| papers/overview_acl.pdf | overview | дубль task_overview (ACL Anthology) | | https://aclanthology.org/2026.semeval-1.452/ | | |

Примечание: места посчитаны по таблицам статьи-обзора среди команд, приславших статью; в полном лидерборде могут быть команды без статьи. Разбор самих статей — в `research/notes/`. Команды CLRG/DUTH/hllwan/NTNU-SMIL/YangS частично относятся к Track B. SemEval-2026 Task 2 (VA по эссе) - другая задача, не скачивалась.

## Лидерборд
Источник: overview arXiv:2604.07066, Table 2/3 и Appendix E (Tables 9-12; S/N в них - алфавитный номер, не место; ST1 RMSE - меньше лучше, ST2/3 cF1 - больше лучше). Учтены только команды, приславшие статью.

Русский (rus-rest), топ:
- ST1 (RMSE): PAI 1.2190, TeleAI 1.2456; HUS@NLP-VNU 1.3075; baseline Kimi-K2 1.7768, Qwen3-14B 2.1528.
- ST2 (cF1): PAI 0.5793, TeleAI 0.5736, PALI 0.5724, nchellwig 0.5640; TeamLasse 0.5253; baseline Kimi-K2 0.4242.
- ST3 (cF1): PAI 0.5599, PALI 0.5496, Takoyaki 0.5130, nchellwig 0.5083; ALPS-Lab 0.5042; baseline Kimi-K2 0.2963.
Татарский: ST1 PAI 1.5294, Habib 1.6041; ST2 nchellwig 0.5119, Takoyaki 0.5092; ST3 Takoyaki 0.4736, nchellwig 0.4557.
Украинский: ST1 PAI 1.1888, TeleAI 1.3234; ST2 PAI 0.5787, TeleAI 0.5712; ST3 PAI 0.5437, PALI 0.5307.
Английский rest: ST1 LogSigma 1.1035, Bert Kittens 1.1812; ST2 Takoyaki 0.7021, nchellwig 0.6985; ST3 Takoyaki 0.6514, nchellwig 0.6403.
Track B (RMSE): eng-env LogSigma 1.4734; deu-pol LogSigma 1.3417; zho-env YangS_team 0.5468; pcm-pol CYUT 1.1024; swa-pol LogSigma 1.7959.
Страница Codabench (live): Track A https://www.codabench.org/competitions/10918/#/results-tab ; Track B https://www.codabench.org/competitions/11139/#/results-tab (не сохранялась, динамическая).

## Репозитории и данные
- Официальный репозиторий (данные train/dev/test с золотом, starter kit, evaluation_script, sample submissions): https://github.com/DimABSA/DimABSA2026 (task-dataset/track_a, track_b, trial; starter_kit/task1, task2task3). Папка `external/` в git не хранится, команда клонирования — в `research/directions/00_common.md`.
- Код участников (ссылки взяты из статей и конспектов, не проверялись на актуальность):
  - TeleAI (ST1): https://github.com/yanzhou06/SemEval-2026-Task3-subtask1-code
  - nchellwig (ST2/3, код и ответы моделей): https://github.com/NilsHellwig/nchellwig-dimabsa
  - LogSigma: https://github.com/baraahekal/SemEval2026-LogSigma
  - ALPS-Lab: https://github.com/connectionRst/DimABSA2026
  - HUS@NLP-VNU: https://github.com/hiimhoanglam/HUS-NLP-VNU-at-SemEval-2026-Task-3-DSSA-GCN-and-DPO
  - ICT-NLP: https://github.com/huangly312/SemEval2026-task3-DimASR
  - NYCU Speech Lab: https://github.com/QuAAAAA/ensemble
  - kevinyu66: https://github.com/Kevinyu66/dimaste
  - SokraTUM: https://github.com/denislaschenko/HCC_dimABSA/tree/main/src
  - ssurface3: https://github.com/ssurface3/dimabsa
  - RPI Team: https://github.com/modim2rpi/dimabsa_rpi
  - CYUT (Track B): https://github.com/YiMin0130/CYUT-SemEval2026-Task3.git
  - CLRG (Track B): https://github.com/pineconedad/AdaptStance
  - прочие: PUEB https://github.com/OskarRiewe/SemEval2026_PUEB_DimASR ; looploop https://github.com/kiss-the-rain/DimABSA2026 ; hdharpure https://github.com/harshalDharpure/SemEval-2026-Task-3 ; NCL-BU https://github.com/tongwu17/SemEval-2026-Task3-Track-A ; Scmhl5 https://github.com/haohuanchen/UUA ; PICT https://github.com/omkardj2/DimASR ; Team VYN https://github.com/VishalRepos/DimABSA2026 ; DualAxis AI https://github.com/SolomonM-Kebede/ProjectNLP-DimABSA2026 ; QuadAI (dev-код) https://github.com/aaronlifenghan/ABSentiment
- Baseline: Kimi-K2 Thinking и Qwen3-14B (Track A), Mistral-3-14B и mBERT (Track B) - см. overview и starter_kit.
- Google Group: dimabsa-participants; Discord - в README репозитория.
- В статьях PAI, Takoyaki и PALI ссылок на код нет.

## Не найдено / пробелы
- Заголовки статей взяты из оглавления ACL Anthology; разбор содержимого каждой статьи — в `research/notes/`.
- Колонка «место» посчитана по таблицам статьи-обзора (только команды со статьёй); официальное место по полному лидерборду может быть ниже.
- Для PAI, Takoyaki и PALI ссылок на код в статьях нет; отдельно репозитории не искались.
- Live-страницы Codabench не сохранены (динамические).
- Отдельной статьи про русский/татарский/украинский корпус помимо общей DimABSA (Lee et al.) не найдено.
- Возможны пропуски среди 42 статей: не включены работы, не содержащие "Task 3" в заголовке или не найденные по оглавлению.
