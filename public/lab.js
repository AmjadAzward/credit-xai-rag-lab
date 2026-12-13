const el = id => document.getElementById(id);
async function start() {
  const {credit, cases} = await (await fetch('/demo.json')).json();
  const sliders = ['income', 'loan', 'score'].map(el);
  function predict() {
    sliders.forEach((s, i) => {
      document.querySelectorAll('output')[i].value =
        (i < 2 ? '$' : '') + Number(s.value).toLocaleString('en-US');
    });
    const p = credit[sliders.map(s => s.value).join('-')];
    el('prob').textContent = p.toFixed(2) + '%';
    el('decision').textContent = (p >= 50 ? 'Approved' : 'Declined') + ' at a 50% threshold';
  }
  sliders.forEach(s => s.oninput = predict);
  predict();

  const list = el('cases');
  function show() {
    const row = cases[list.value];
    el('question').textContent = row?.question ?? 'No matches. Try a shorter search.';
    el('info').textContent = row ? row.coverage + '% coverage · ' + row.split + ' split' : '';
    el('answer').hidden = !row;
    el('answer').textContent = row?.answer ?? '';
    el('source').textContent = row ? 'Top result: ' + row.source.replaceAll('_', ' ') +
      ' · Expected: ' + (row.expected ? 'answer' : 'abstain') +
      ' · Actual: ' + (row.refused ? 'abstained' : 'answered') : '';
  }
  function filter() {
    list.replaceChildren();
    cases.forEach((row, i) => {
      if (row.question.toLowerCase().includes(el('query').value.trim().toLowerCase()))
        list.add(new Option(row.question, i));
    });
    list.disabled = !list.length;
    show();
  }
  list.onchange = show;
  el('query').oninput = filter;
  filter();
}
start().catch(() => {
  document.querySelector('main').textContent = 'Demo data unavailable. Reload to retry.';
});
