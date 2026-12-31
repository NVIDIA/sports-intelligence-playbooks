// The native select owns the options and selection for both dashboard frameworks.
const filterMenus = new WeakMap();

function syncFilterDropdown(select) {
  if (!filterMenus.has(select)) filterMenus.set(select, createFilterDropdown(select));
  filterMenus.get(select)();
}

function createFilterDropdown(select) {
  const label = select.labels[0];
  const menu = document.createElement('details');
  menu.className = 'ms-wrap';
  menu.name = 'dashboard-filters';
  menu.innerHTML = '<summary class="ms-trigger"><span class="ms-trigger-text"></span><span class="ms-caret" aria-hidden="true">▼</span></summary><div class="ms-dropdown"></div>';
  const trigger = menu.querySelector('summary');
  const caption = menu.querySelector('.ms-trigger-text');
  const list = menu.querySelector('.ms-dropdown');
  select.after(menu);
  select.hidden = true;

  function onlyModel() {
    return select.name === 'model' && select.options.length === 1 ? select.options[0] : null;
  }

  function sync() {
    const model = onlyModel();
    const selected = model ? [model.label] : Array.from(select.selectedOptions, option => option.label);
    const text = selected.join(', ') || 'All';
    caption.textContent = text;
    caption.title = text;
    trigger.classList.toggle('has-sel', selected.length > 0);
    trigger.setAttribute('aria-label', label.textContent + ', ' + text);
    trigger.setAttribute('aria-disabled', String(select.disabled));
    trigger.tabIndex = select.disabled ? -1 : 0;
    const description = select.getAttribute('aria-describedby');
    if (description) trigger.setAttribute('aria-describedby', description);
    if (select.disabled) menu.open = false;
    for (const input of list.querySelectorAll('input')) {
      const index = Number(input.value);
      input.checked = index < 0 ? !selected.length : Boolean(select.options[index]?.selected);
    }
  }

  function addChoice(index, text) {
    const row = document.createElement('label');
    row.className = index < 0 ? 'ms-opt all-opt' : 'ms-opt';
    const input = document.createElement('input');
    input.type = select.multiple ? 'checkbox' : 'radio';
    input.name = select.id + '-choice';
    input.value = index;
    row.append(input, document.createTextNode(text));
    list.append(row);
  }

  menu.addEventListener('toggle', () => {
    if (!menu.open) return;
    list.replaceChildren();
    const model = onlyModel();
    if (model) {
      const checkpoint = document.createElement('div');
      checkpoint.className = 'ms-checkpoint';
      checkpoint.textContent = model.value;
      list.append(checkpoint);
    } else {
      if (select.multiple) addChoice(-1, 'All');
      for (const option of select.options) addChoice(option.index, option.text);
    }
    sync();
  });
  list.addEventListener('change', event => {
    const index = Number(event.target.value);
    if (index < 0) select.selectedIndex = -1;
    else select.options[index].selected = event.target.checked;
    if (!select.multiple) {
      menu.open = false;
      trigger.focus();
    }
    select.dispatchEvent(new Event('change', {bubbles: true}));
    sync();
  });
  trigger.addEventListener('click', event => {
    if (select.disabled) event.preventDefault();
  });
  label.addEventListener('click', () => trigger.focus());
  menu.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menu.open) {
      event.stopPropagation();
      menu.open = false;
      trigger.focus();
    }
  });
  return sync;
}

function dismissFilterMenus(event) {
  for (const menu of document.querySelectorAll('.ms-wrap[open]')) {
    if (!menu.contains(event.target)) menu.open = false;
  }
}

document.addEventListener('pointerdown', dismissFilterMenus);
document.addEventListener('focusin', dismissFilterMenus);
