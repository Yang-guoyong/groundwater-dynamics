# Verona 主题配色方案

配色在根目录 `beamerthemeVerona.sty` 顶部 `\definecolor` 处修改，改完重新 `quarto render` 即全局生效。`\usetheme[red]{Verona}` 中的选项决定主结构色用哪一组。

> 注意：主题文件必须留在工程根目录（与 `.qmd` 同级）。TeX Live 自带一份原生 `beamerthemeVerona.sty`（`texmf-dist/tex/latex/beamer-verona/`），若本工程这份被改名或挪进子目录，LaTeX 会静默加载原生版，表现为配色变回 `(0,51,102)`、作者字号回到 `\small`。

**本工程当前采用方案 7（橄榄墨绿）**，见下方第 7 组。

原版定义：

```latex
\definecolor{Veronagreen}    {RGB}{0,152,0}
\definecolor{Veronablue}     {RGB}{0,51,102}
\definecolor{Veronaorange}   {RGB}{238,118,0}
\definecolor{Veronared}      {RGB}{152,0,0}
\definecolor{Veronagray}     {RGB}{100,100,105}
\definecolor{Veronagrayblue} {RGB}{0,128,128}
\definecolor{Veronagraygreen}{RGB}{128,128,0}
```

可选方案（整组替换上面的定义）：

**1. 柔和砖红（均衡耐看，学术汇报首选）**

```latex
\definecolor{Veronagreen}    {RGB}{0,130,0}
\definecolor{Veronablue}     {RGB}{10,60,110}
\definecolor{Veronaorange}   {RGB}{210,100,0}
\definecolor{Veronared}      {RGB}{145,35,35}
\definecolor{Veronagray}     {RGB}{100,100,105}
\definecolor{Veronagrayblue} {RGB}{0,110,110}
\definecolor{Veronagraygreen}{RGB}{110,110,0}
```

**2. 商务灰调深红（严谨理工科、论文答辩）**

```latex
\definecolor{Veronagreen}    {RGB}{10,120,10}
\definecolor{Veronablue}     {RGB}{15,55,95}
\definecolor{Veronaorange}   {RGB}{200,90,0}
\definecolor{Veronared}      {RGB}{120,40,40}
\definecolor{Veronagray}     {RGB}{100,100,105}
\definecolor{Veronagrayblue} {RGB}{0,100,100}
\definecolor{Veronagraygreen}{RGB}{100,100,0}
```

**3. 暖调豆沙柔红（课堂教学、轻松宣讲）**

```latex
\definecolor{Veronagreen}    {RGB}{20,135,20}
\definecolor{Veronablue}     {RGB}{20,65,115}
\definecolor{Veronaorange}   {RGB}{220,110,20}
\definecolor{Veronared}      {RGB}{160,65,65}
\definecolor{Veronagray}     {RGB}{100,100,105}
\definecolor{Veronagrayblue} {RGB}{20,120,120}
\definecolor{Veronagraygreen}{RGB}{120,120,20}
```

**4. 柔和藏蓝（改良默认蓝，不暗沉）**

```latex
\definecolor{Veronagreen}    {RGB}{0,130,0}
\definecolor{Veronablue}     {RGB}{10,68,118}
\definecolor{Veronaorange}   {RGB}{220,105,0}
\definecolor{Veronared}      {RGB}{142,30,30}
\definecolor{Veronagray}     {RGB}{102,102,108}
\definecolor{Veronagrayblue} {RGB}{0,115,115}
\definecolor{Veronagraygreen}{RGB}{115,115,0}
```

**5. 柔红酒红（课程、人文、宣讲，不刺眼）**

```latex
\definecolor{Veronagreen}    {RGB}{10,135,10}
\definecolor{Veronablue}     {RGB}{15,58,98}
\definecolor{Veronaorange}   {RGB}{210,95,0}
\definecolor{Veronared}      {RGB}{145,35,35}
\definecolor{Veronagray}     {RGB}{100,100,105}
\definecolor{Veronagrayblue} {RGB}{0,110,110}
\definecolor{Veronagraygreen}{RGB}{110,110,0}
```

**6. 水鸭青主色调（清新小众，生物/医学/环境学科）**

```latex
\definecolor{Veronagreen}    {RGB}{25,140,140}
\definecolor{Veronablue}     {RGB}{0,80,100}
\definecolor{Veronaorange}   {RGB}{225,120,20}
\definecolor{Veronared}      {RGB}{150,40,40}
\definecolor{Veronagray}     {RGB}{98,98,103}
\definecolor{Veronagrayblue} {RGB}{0,130,130}
\definecolor{Veronagraygreen}{RGB}{120,120,20}
```

**7. 橄榄墨绿（低饱和复古，地质/生态，长时间观看不累）**

```latex
\definecolor{Veronagreen}    {RGB}{60,90,30}
\definecolor{Veronablue}     {RGB}{20,60,90}
\definecolor{Veronaorange}   {RGB}{200,110,30}
\definecolor{Veronared}      {RGB}{135,35,35}
\definecolor{Veronagray}     {RGB}{105,105,110}
\definecolor{Veronagrayblue} {RGB}{10,100,100}
\definecolor{Veronagraygreen}{RGB}{105,105,10}
```

**8. 暖橙商务（活泼但不艳，经管类）**

```latex
\definecolor{Veronagreen}    {RGB}{0,125,0}
\definecolor{Veronablue}     {RGB}{0,48,95}
\definecolor{Veronaorange}   {RGB}{205,92,0}
\definecolor{Veronared}      {RGB}{140,32,32}
\definecolor{Veronagray}     {RGB}{100,100,105}
\definecolor{Veronagrayblue} {RGB}{0,112,112}
\definecolor{Veronagraygreen}{RGB}{112,112,0}
```

## 其他主题选项

`\usetheme[red]{Verona}` 的可选参数：`showheader`、`red`、`gray`、`graytitle`、`colorblocks`、`noframetitlerule`。

## 局部样式微调（已应用于主题文件）

```latex
% 页脚分隔线：固定 12.8cm → 随纸宽自适应
\draw[draw=structure.fg!35] (0mm,3mm) -- (\paperwidth,3mm);
\draw[fill=\structureA,draw=\structureA,yshift=-.5mm] (0mm,3mm) rectangle ++ (1mm,1mm);
\draw[fill=\structureA,draw=\structureA,yshift=-.5mm] (\paperwidth-1mm,3mm) rectangle ++ (1mm,1mm);

% 帧标题下横线缩短 3mm，避免与右侧元素重叠
\draw[line width=1mm,draw=structure.fg,yshift=.5ex] (0,0) -- (\frametitlesidebar-3mm,0);

% 作者字号：\small → \normalsize
\setbeamerfont*{author}{size=\normalsize,series=\bfseries}
```