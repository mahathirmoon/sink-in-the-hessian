# -*- coding: utf-8 -*-
import io, sys

src = io.open('proposal.html', encoding='utf-8').read()
R = []
def rep(old, new, count=1):
    R.append((old, new, count))

M = lambda s: '<span class="m">' + s + '</span>'
CW = 'Ĉ<sub>w,λ</sub>'

# ---- cover / title
rep('<title>Who Pays for Compression? — Final Research Proposal</title>',
    '<title>Who Pays for Compression? — Final Research Proposal (v2)</title>')
rep('<div class="tag">চূড়ান্ত গবেষণা প্রস্তাবনা · FINAL RESEARCH PROPOSAL</div>',
    '<div class="tag">চূড়ান্ত গবেষণা প্রস্তাবনা · FINAL RESEARCH PROPOSAL · সংস্করণ ২</div>')
rep('<tr><td>তারিখ</td><td>১৫ নভেম্বর ২০২৬</td></tr>',
    '<tr><td>তারিখ ও সংস্করণ</td><td>১৫ নভেম্বর ২০২৬ · সংস্করণ ২ (পরিমার্জিত)</td></tr>')

# ---- change log after TOC
rep('<!-- ============ 1 ============ -->',
'''<h2>সংস্করণ ২-এ যা বদলেছে</h2>
<table>
<tr><th style="width:21%">বিষয়</th><th style="width:27%">আগে</th><th>এখন</th><th style="width:13%">কোথায়</th></tr>
<tr><td>Regularization</td><td>Theory আর SVD-র সূত্রে আলাদা matrix</td><td>একটাই matrix ''' + M(CW) + ''', তিন পদ্ধতি আর κ পরীক্ষায় হুবহু</td><td>§৫.১, §১১.১</td></tr>
<tr><td>H2-র predictor</td><td>শুধু ''' + M('κ̄') + '''</td><td>Primary ''' + M('κ') + ''' (theorem-এর রাশি); secondary ''' + M('κ̄') + ''', নতুন Proposition 2 দিয়ে যুক্ত</td><td>§৪.২, §৫.২, §১৪.৪</td></tr>
<tr><td>Multiple comparison</td><td>সব hypothesis-এ ৯টা cell</td><td>H1, H3: ৯টা; H2, H4: ৬টা; GPTQ-র skew আলাদা exploratory</td><td>§১৫</td></tr>
<tr><td>Headline level</td><td>শুধু মোটা অক্ষরে চিহ্নিত</td><td>স্পষ্ট নির্বাচন-নিয়ম আর default</td><td>§১১.২</td></tr>
<tr><td>Non-inferiority</td><td>১০% relative</td><td>১.০ percentage point, absolute</td><td>§৪.২, §১৫</td></tr>
<tr><td>BPB scoring</td><td>সংক্ষিপ্ত বর্ণনা</td><td>পূর্ণ convention: start token, masking, byte গোনা</td><td>§১৪.২</td></tr>
<tr><td>Compute</td><td>শুধু মোট সংখ্যা</td><td>প্রতি-run অনুমান আর পাইলটে মাপার protocol</td><td>§১৮</td></tr>
</table>

<!-- ============ 1 ============ -->''')

# ---- RQ / hypotheses
rep('<td>যে layer আর ভাষায় <span class="m">κ̄</span> বড়, সেখানে error ratio বড়।</td>',
    '<td>যে layer আর ভাষায় <span class="m">κ</span> বড়, সেখানে error ratio বড়।</td>')
rep('<tr><td>H2</td><td><span class="m">κ̄</span> layer-স্তরের error ratio predict করে।</td><td>SVD আর pruning-এ fixed-effect regression-এর slope <span class="m">β &gt; 0</span>, CI শূন্য বাদ দেয়; ≥২টা মডেলে।</td></tr>',
    '<tr><td>H2</td><td><span class="m">κ</span> layer-স্তরের error ratio predict করে।</td><td><b>Primary:</b> ' + M('log r') + ' বনাম ' + M('log κ') + '-র fixed-effect slope ' + M('β &gt; 0') + ', CI শূন্য বাদ দেয়; SVD আর pruning-এ, ≥২টা মডেলে। <b>Secondary (pre-registered):</b> একই পরীক্ষা ' + M('κ̄') + ' দিয়ে।</td></tr>')
rep('সব ভাষার গড় D ১০%-এর বেশি (relative) বাড়ে না;',
    'গড় D-র বৃদ্ধির CI-র উপরের সীমা ≤ ১.০ percentage point;')
rep('<td>SVD আর pruning-এ confirmatory (৩ seed); GPTQ-তে exploratory (২ seed)।</td>',
    '<td>SVD আর pruning-এ confirmatory (৩ seed, ৬টা cell); GPTQ-তে আলাদা exploratory বিশ্লেষণ (২ seed)।</td>')
rep('<p>দুই রকম ফলাফলই প্রকাশযোগ্য:',
'''<p><b>Headline setting</b> মানে প্রতিটা পদ্ধতির একটা নির্দিষ্ট level; সেটা কীভাবে বাছা হয় §১১.২-এ লেখা।</p>
<p><b>Non-inferiority margin</b> ১.০ percentage point (absolute) এখনই স্থির করা হলো, পাইলটের ফল দেখার আগে। যুক্তি: headline level বাছা হয় English D ≈ ৫%-এ, আর ১.০ pp তার এক-পঞ্চমাংশ। Relative margin নেওয়া হয়নি, কারণ D ছোট হলে অনুপাত অস্থির হয়।</p>
<p>দুই রকম ফলাফলই প্রকাশযোগ্য:''')

# ---- theory 5.1
rep('<p><span class="m">Ĉ<sub>w,λ</sub></span> সবসময় positive definite, তাই singular covariance-এর সমস্যা থাকে না। GPTQ-র damping আর SVD-র <span class="m">chol(C + λI)</span> ঠিক এই regularization-ই করে, তাই theorem সেই objective নিয়ে যেটা বাস্তবে optimize হয়।</p>',
'<p>' + M(CW) + ''' সবসময় positive definite আর এর trace ১, তাই singular covariance-এর সমস্যা থাকে না। <b>এই একটাই matrix তিন পদ্ধতিতে আর κ পরীক্ষায় হুবহু ব্যবহার হবে</b> (§১১.১), তাই theorem ঠিক সেই objective নিয়ে যেটা বাস্তবে optimize হয়।</p>
<p>প্রতিটা calibration condition একটা ওজন-vector ''' + M('w') + ''': EN-এ পুরো ওজন English-এ; MIX-এ ''' + M('w<sub>g</sub> = tr(C<sub>g</sub>) / Σ<sub>h</sub> tr(C<sub>h</sub>)') + ''', যেটা raw sum-এর সমান; BAL-এ ''' + M('w<sub>g</sub> = 1/G') + '''।</p>''')

# ---- Proposition 2 before bound table
rep('<table>\n<tr><th>Calibration</th><th>বাংলার কার্যকর ওজন</th>',
'''<div class="box">
<b>Proposition 2 (error ratio-র সঠিক রূপ)।</b> ''' + M('M') + '''-এর eigenvalue ''' + M('σ<sub>i</sub>') + ''' আর eigenvector ''' + M('v<sub>i</sub>') + ''' হলে
<div class="math" style="background:none;margin:4px 0">r<sub>g</sub> = ẽ<sub>g</sub> / ẽ<sub>w,λ</sub> = Σ<sub>i</sub> μ<sub>i</sub> σ<sub>i</sub>, &nbsp;&nbsp; μ<sub>i</sub> = ‖B v<sub>i</sub>‖² / Σ<sub>j</sub> ‖B v<sub>j</sub>‖²</div>
অর্থাৎ error ratio হলো mismatch spectrum-এর ওজনযুক্ত গড়; ওজন ''' + M('μ<sub>i</sub>') + ''' বলে whitened error-এর কত অংশ কোন দিকে পড়েছে। তাই ''' + M('σ<sub>min</sub> ≤ r<sub>g</sub> ≤ σ<sub>max</sub> = κ<sub>g</sub>') + '''।<br>
<b>Corollary 3 (isotropic error)।</b> Error সব দিকে সমান ছড়ালে (''' + M('μ<sub>i</sub> = 1/n') + '''), ''' + M('r<sub>g</sub> = κ̄<sub>g</sub> = tr(Ĉ<sub>w,λ</sub><sup>−1</sup> Ĉ<sub>g</sub>) / n') + '''।<br>
তাই ''' + M('κ') + ''' হলো worst-case predictor (Theorem 1), আর ''' + M('κ̄') + ''' হলো গড়-ক্ষেত্রের predictor, যেটা isotropic error ধরে নেয়। বাস্তব ''' + M('r') + ''' এই দুইয়ের মাঝামাঝি কোথায় পড়ে, সেটাই H2 মাপে।
</div>
<table>
<tr><th>Calibration</th><th>বাংলার কার্যকর ওজন</th>''')

# ---- 5.3 table
rep('<td>Hessian <span class="m">H = 2C</span> দিয়ে quantization error ঠিক করে।</td>',
    '<td>Hessian হিসেবে ' + M('H = ' + CW) + ' নিয়ে quantization error ঠিক করে।</td>')
rep('<td><span class="m">S = chol(C + λI)</span> দিয়ে whiten করে <span class="m">WS</span>-কে rank-r-এ কাটে।</td>',
    '<td>' + M('S = chol(' + CW + ')') + ' দিয়ে whiten করে ' + M('WS') + '-কে rank-r-এ কাটে।</td>')
rep('<td>Channel j-র score <span class="m">‖W[:, j]‖ · √C<sub>jj</sub></span>।</td>',
    '<td>Channel j-র score ' + M('‖W[:, j]‖ · √(' + CW + ')<sub>jj</sub>') + '।</td>')

# ---- method
rep('<li><b>ব্যবহার:</b> তিন পদ্ধতিতেই <span class="m">C</span>-র জায়গায় <span class="m">C<sub>bal</sub></span> বসে। আর কিছু বদলায় না।</li>',
    '<li><b>ব্যবহার:</b> ' + M('C<sub>bal</sub>') + '-এর trace ১, তাই ' + M('Ĉ<sub>bal,λ</sub> = (1 − λ) C<sub>bal</sub> + (λ/n) I') + '। তিন পদ্ধতিতেই এই matrix বসে; আর কিছু বদলায় না।</li>')

# ---- section 11
rep('<th style="width:19%">Level (headline মোটা)</th>', '<th style="width:19%">Level</th>')
rep('<td>Asymmetric, group size ১২৮, damping ০.০১, layer ধরে sequential; block-এর সাতটা projection-ই।</td><td>৪-bit, <b>৩-bit</b></td>',
    '<td>Asymmetric, group size ১২৮, layer ধরে sequential; block-এর সাতটা projection-ই। Hessian: ' + M(CW) + '।</td><td>৪-bit, ৩-bit</td>')
rep('<td><span class="m">S = chol(C + λI)</span>; <span class="m">SVD(WS)</span> কেটে',
    '<td>' + M('S = chol(' + CW + ')') + '; <span class="m">SVD(WS)</span> কেটে')
rep('<td>১০, <b>২০</b>, ৩০% parameter কমানো</td>', '<td>১০, ২০, ৩০% parameter কমানো</td>')
rep('score <span class="m">‖W<sub>down</sub>[:, j]‖ · √C<sub>jj</sub></span>;',
    'score ' + M('‖W<sub>down</sub>[:, j]‖ · √(' + CW + ')<sub>jj</sub>') + ';')
rep('<td>১০, <b>২০</b>, ৩০% channel</td>', '<td>১০, ২০, ৩০% channel</td>')
rep('<ul>\n  <li>কোনো recovery fine-tuning নেই, যাতে calibration-এর প্রভাব আলাদা করে দেখা যায়।</li>',
'''<h2>১১.১ একটাই covariance convention</h2>
<p>সব জায়গায় একই matrix: ''' + M(CW + ' = (1 − λ) Ĉ<sub>w</sub> + (λ/n) I') + ''', ''' + M('λ = 0.01') + '''। আলাদা কোনো "+λI" বা আলাদা damping কোথাও নেই।</p>
<table>
<tr><th style="width:22%">কোথায়</th><th style="width:30%">কীভাবে ব্যবহার হয়</th><th>মন্তব্য</th></tr>
<tr><td>GPTQ</td><td>''' + M('H = ' + CW) + '''</td><td>GPTQ ''' + M('H') + '''-এর scale-এ নিরপেক্ষ। প্রচলিত damping ''' + M('H + δ · mean(diag H) · I') + '''-র সাথে হুবহু সমতুল্য, ''' + M('δ = λ / (1 − λ) ≈ 0.0101') + ''' ধরলে। Sequential pass-এ প্রতি layer-এ ''' + M('Ĉ<sub>g</sub>') + ''' নতুন করে জমে।</td></tr>
<tr><td>Whitened SVD</td><td>''' + M('S = chol(' + CW + ')') + '''</td><td>SVD-ও scale-এ নিরপেক্ষ।</td></tr>
<tr><td>Structured pruning</td><td>score-এ ''' + M('(' + CW + ')<sub>jj</sub>') + '''</td><td>Regularization প্রতিটা diagonal-এ একই ধ্রুবক যোগ করে।</td></tr>
<tr><td>''' + M('κ, κ̄, r') + '''</td><td>একই ''' + M(CW) + '''</td><td>Theorem, compression আর পরীক্ষা একই matrix-এ।</td></tr>
</table>
<p>''' + M('λ') + '''-র sensitivity (''' + M('0.001, 0.01, 0.1') + ''') দেখা হবে SVD আর pruning-এ, Qwen3-0.6B-তে।</p>

<h2>১১.২ Headline level</h2>
<p>Headline level হলো প্রতিটা পদ্ধতির সেই একটা level, যেখানে H1, H3 আর H4 পরীক্ষা হয় এবং বাড়তি seed চলে। বাকি level সব condition-এ ১টা seed-এ চলে আর Fig 3-তে দেখানো হয়।</p>
<div class="box"><b>নির্বাচনের নিয়ম (OSF freeze-এর আগে)।</b> পাইলটে, Qwen3-0.6B-তে EN calibration দিয়ে, প্রতিটা পদ্ধতির যে level-এ <b>English D</b> ৫%-এর সবচেয়ে কাছে, সেটাই headline; সব মডেলে একই level। নির্বাচনে শুধু English D দেখা হয়; বাংলার D বা BAL-এর ফল দেখা হয় না।</div>
<table>
<tr><th style="width:28%">পদ্ধতি</th><th style="width:30%">Default (প্রত্যাশা)</th><th>পাইলটে বদলাতে পারে</th></tr>
<tr><td>GPTQ</td><td>৪-bit</td><td>৩-bit</td></tr>
<tr><td>Whitened SVD</td><td>২০% parameter কমানো</td><td>১০% বা ৩০%</td></tr>
<tr><td>Structured pruning</td><td>২০% channel</td><td>১০% বা ৩০%</td></tr>
</table>
<p>Default-গুলো প্রত্যাশা, ফলাফল নয়। <b>কেন ৫%:</b> তিন পদ্ধতিকে কাছাকাছি English ক্ষতিতে তুলনা করা যায়, আর মডেল ভেঙে পড়ার অঞ্চল এড়ানো যায়।</p>

<h2>১১.৩ অন্যান্য নিয়ম</h2>
<ul>
  <li>কোনো recovery fine-tuning নেই, যাতে calibration-এর প্রভাব আলাদা করে দেখা যায়।</li>''')
rep('একটা GPTQ-৩ checkpoint আসলে bit-pack করে', 'একটা headline GPTQ checkpoint আসলে bit-pack করে')

# ---- section 13
rep('packed GPTQ-৩ একটা', 'packed GPTQ (headline) একটা')
rep('§১৭-র সাতটা পরীক্ষার ফল।', '§১৭-র নয়টা পরীক্ষার ফল।')

# ---- section 14
rep('  <li>প্রতিটা FLORES বাক্য আলাদাভাবে score হয়। Qwen-এর tokenizer-এ BOS নেই, তাই শুরুতে <code>&lt;|endoftext|&gt;</code>; Llama-তে নিজের BOS।</li>\n',
    '  <li>প্রতিটা FLORES বাক্য আলাদাভাবে score হয়; সঠিক নিয়ম §১৪.২-এ।</li>\n')
rep('<h2>১৪.২ Downstream: Belebele (cloze)</h2>',
'''<h2>১৪.২ BPB scoring convention</h2>
<table>
<tr><th style="width:22%">বিষয়</th><th>নিয়ম</th></tr>
<tr><td>Text</td><td>FLORES বাক্য; Unicode NFC; দুই পাশের whitespace বাদ; আর কোনো পরিবর্তন নয়।</td></tr>
<tr><td>Tokenization</td><td><code>add_special_tokens=False</code> দিয়ে tokenize, তারপর হাতে ঠিক একটা start token বসানো।</td></tr>
<tr><td>Start token</td><td>Llama: <code>&lt;|begin_of_text|&gt;</code>। Qwen3: <code>&lt;|endoftext|&gt;</code>, কারণ Qwen-এর tokenizer-এ BOS নেই। Token ID code-এ assert করা হবে।</td></tr>
<tr><td>কোন token score হয়</td><td>বাক্যের প্রতিটা আসল token, start token আর আগের token-গুলোর শর্তে। Start token নিজে score হয় না। EOS যোগও হয় না, score-ও হয় না।</td></tr>
<tr><td>Masking</td><td>ডান দিকে padding; pad অবস্থান attention mask দিয়ে loss থেকে বাদ।</td></tr>
<tr><td>Truncation</td><td>নেই। সবচেয়ে লম্বা বাক্য context-এর ভেতরে আছে কিনা assert।</td></tr>
<tr><td>Precision</td><td>Logit float32-এ নিয়ে log-softmax; NLL nat-এ যোগ করে ''' + M('ln 2') + ''' দিয়ে ভাগ।</td></tr>
<tr><td>Byte</td><td>Normalize-করা বাক্যের UTF-8 byte সংখ্যা; start token-এর কোনো byte ধরা হয় না।</td></tr>
<tr><td>সমষ্টি</td><td>''' + M('BPB = Σ bit / Σ byte') + ''' পুরো corpus-এ (micro-average), বাক্যপ্রতি গড় নয়।</td></tr>
<tr><td>সামঞ্জস্য</td><td>একই নিয়ম base আর সব compressed checkpoint-এ; batch size ১ আর N-এ ফল মেলে কিনা পরীক্ষা (§১৭)।</td></tr>
</table>

<h2>১৪.৩ Downstream: Belebele (cloze)</h2>''')
rep('  <li>একই template একটা মডেলের সব checkpoint-এ।</li>',
    '  <li>একই start-token নিয়ম (§১৪.২); শুধু উত্তরের token score হয়, আর উত্তরের token সংখ্যা দিয়ে normalize।</li>\n  <li>একই template একটা মডেলের সব checkpoint-এ।</li>')
rep('<h2>১৪.৩ κ পরীক্ষা (H2)</h2>', '<h2>১৪.৪ κ পরীক্ষা (H2)</h2>')
rep('হিসাব হয় analysis <b>A</b> থেকে। <span class="m">κ̄</span> গড় ক্ষেত্রের predictor, <span class="m">κ</span> worst-case bound।</li>',
    'হিসাব হয় analysis <b>A</b> থেকে, compression-এ ব্যবহৃত একই ' + M(CW) + ' দিয়ে।</li>')
rep('<li><b>Hypothesis:</b> <span class="m">log r = β · log κ̄ + (layer × site × condition) fixed effect</span>; layer ধরে cluster bootstrap।</li>',
'''<li><b>Primary hypothesis:</b> ''' + M('log r = β · log κ + (layer × site × condition) fixed effect') + '''; layer ধরে cluster bootstrap। ''' + M('κ') + ''' theorem-এর নিজের রাশি।</li>
  <li><b>Secondary (pre-registered):</b> একই regression ''' + M('κ̄') + ''' দিয়ে; ভিত্তি Corollary 3। দুটোর ফল আলাদা হলে দুটোই রিপোর্ট হবে।</li>
  <li><b>বর্ণনামূলক:</b> bound কতটা আঁটসাঁট, অর্থাৎ ''' + M('r / κ') + '''-এর বণ্টন।</li>''')

# ---- section 15
rep('<li><b>Multiple comparison:</b> H1, H3, H4 প্রতিটায় ৯টা cell (৩ পদ্ধতি × ৩ মডেল); Holm–Bonferroni, α = ০.০৫।</li>',
'''<li><b>Non-inferiority (H3):</b> গড় D(BAL) − গড় D(EN)-এর 95% CI-র উপরের সীমা ≤ ১.০ percentage point।</li>
  <li><b>Multiple comparison:</b> প্রতিটা family-র ভেতরে Holm–Bonferroni, α = ০.০৫।
    <ul>
      <li>H1 আর H3: ৯টা cell (৩ পদ্ধতি × ৩ মডেল)।</li>
      <li>H2 (primary) আর H4 (confirmatory): ৬টা cell (SVD ও pruning × ৩ মডেল)।</li>
      <li>GPTQ-র skew আর ''' + M('κ̄') + '''-র secondary পরীক্ষা এই family-গুলোর বাইরে, আলাদাভাবে চিহ্নিত।</li>
    </ul></li>''')

# ---- section 16
rep('<td>X: <span class="m">log κ̄</span>। Y: <span class="m">log r</span>। বিন্দু: (layer, site, ভাষা); রং: ভাষা; panel: SVD ও pruning। ধূসর রেখা: bound <span class="m">r = κ</span>।</td>',
    '<td>X: ' + M('log κ') + ' (উপরের সারি, primary) আর ' + M('log κ̄') + ' (নিচের সারি, secondary)। Y: ' + M('log r') + '। বিন্দু: (layer, site, ভাষা); রং: ভাষা; কলাম: SVD ও pruning। উপরের সারিতে ধূসর রেখা: bound ' + M('r = κ') + '।</td>')

# ---- section 17
rep('<li>Packed GPTQ checkpoint-এর size সূত্রের সাথে মেলে, আর খোলা weight fake-quant weight-এর সমান।</li>',
'''<li>Packed GPTQ checkpoint-এর size সূত্রের সাথে মেলে, আর খোলা weight fake-quant weight-এর সমান।</li>
  <li>BPB batch size ১ আর N-এ একই (পার্থক্য ০.০১%-এর কম)।</li>
  <li>EN condition-এ আমাদের GPTQ, reference GPTQ-র (damping ''' + M('δ = λ/(1 − λ)') + ''') সাথে মেলে (BPB-র পার্থক্য ০.১%-এর কম)।</li>''')

# ---- section 18
rep('<tr><th>ধাপ</th><th style="width:16%">GPU-ঘণ্টা</th><th style="width:40%">মন্তব্য</th></tr>',
    '<tr><th>ধাপ</th><th style="width:13%">GPU-ঘণ্টা</th><th style="width:47%">ধরে নেওয়া সময় ও মন্তব্য</th></tr>')
rep('<tr><td>Main grid (৩ মডেল × ২৪ checkpoint, seed ০)</td><td>৬.৫</td><td></td></tr>',
    '<tr><td>Main grid (৩ মডেল × ২৪ checkpoint, seed ০)</td><td>৬.৫</td><td>প্রতি মডেলে: stats pass ~১২ মিনিট; ১৮টা FLORES eval × ~২.৫ মিনিট; ৬টা GPTQ run × ~১০ মিনিট</td></tr>')
rep('<tr><td>বাড়তি ২ seed × ৩ condition (headline)</td><td>৫.৭</td><td></td></tr>',
    '<tr><td>বাড়তি ২ seed × ৩ condition (headline)</td><td>৫.৭</td><td>প্রতি (মডেল, seed): stats pass + ৬টা eval + ৩টা GPTQ run ≈ ৫৭ মিনিট</td></tr>')
rep('<tr><td>Skew পরীক্ষা</td><td>২.০</td><td></td></tr>',
    '<tr><td>Skew পরীক্ষা</td><td>২.০</td><td>৩৬টা eval (SVD, pruning; ৩ seed) + Qwen3-0.6B-তে ৪টা GPTQ run</td></tr>')
rep('<tr><td>Qwen3-4B (headline)</td><td>৪.০</td><td></td></tr>',
    '<tr><td>Qwen3-4B (headline)</td><td>৪.০</td><td>stats pass ~৩০ মিনিট; ৩টা GPTQ run × ~৪৮ মিনিট; eval ~৮ মিনিট করে</td></tr>')
rep('<p>সব সংখ্যা পরিকল্পনার অনুমান। পাইলট থেকে হিসাব ৪২ ঘণ্টা ছাড়ালে',
'''<div class="box warn"><b>এই অনুমান আশাবাদী হতে পারে।</b> তাই পাইলটে আলাদা করে মাপা হবে: মডেল load, stats pass, SVD factor তৈরি, GPTQ, FLORES eval, Belebele, আর প্রতিটার peak VRAM। তারপর উপরের প্রতিটা সারি মাপা সময় দিয়ে নতুন করে হিসাব হবে, আর main grid শুরুর আগে সেই table OSF-এ যাবে।</div>
<p>পাইলট থেকে হিসাব ৪২ ঘণ্টা ছাড়ালে''')

# ---- Q&A
rep('<td>Theorem শুধু layer-এর upper bound দেয়; সম্পর্কটা আলাদা hypothesis (H2)।</td>',
    '<td>Theorem upper bound দেয়; Proposition 2 দেখায় error ratio হলো mismatch spectrum-এর ওজনযুক্ত গড়। Predict করে কিনা সেটা আলাদা hypothesis (H2)।</td>')

# ---- diagram
rep('<text class="cs" x="797" y="831">κ̄ (A থেকে) বনাম r (B থেকে)</text>',
    '<text class="cs" x="797" y="831">κ, κ̄ (A থেকে) বনাম r (B থেকে)</text>')
rep('<text class="cs" x="388" y="1101">κ̄ বনাম error ratio</text>',
    '<text class="cs" x="388" y="1101">κ বনাম error ratio</text>')

# ---- timeline / checklist
rep('<td>Framing সিদ্ধান্ত; OSF freeze</td>', '<td>Headline level ও framing সিদ্ধান্ত; OSF freeze</td>')
rep('<td>Sanity ১, ৩–৬ পাস</td>', '<td>Sanity ১, ৩–৬, ৮ পাস</td>')
rep('☐ Sanity ১, ৩–৬ পাস',
    '☐ Sanity ১, ৩–৬, ৮ পাস<br>\n☐ সপ্তাহ ২: headline level বাছাই; margin ও scoring convention-সহ OSF freeze')

out = src
fail = 0
for i, (old, new, count) in enumerate(R):
    n = out.count(old)
    if n != count:
        fail += 1
        print('MISMATCH #%d: found %d expected %d :: %s' % (i, n, count, old[:70]))
    out = out.replace(old, new)
if fail:
    sys.exit(1)
io.open('proposal_v2.html', 'w', encoding='utf-8').write(out)
print('ok, replacements:', len(R), 'chars', len(src), '->', len(out))
