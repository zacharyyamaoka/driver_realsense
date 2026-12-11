// WHY (Zach, 2026-12-10: wide type tables "is there a way to like make it expand into more of a modal where I can
// see it better"): Material only gives a table a sideways scroller. Every table gets an expand button in its corner
// that opens a copy of it in a near-full-screen dialog where long cells wrap freely; Esc, the x or a click outside
// closes it. From package_template (docs/javascripts/table-expand.js); `copier update` to pick up changes.
(function () {
  function dialog() {
    let d = document.getElementById("table-expand-dialog");
    if (d) return d;
    d = document.createElement("dialog");
    d.id = "table-expand-dialog";
    d.className = "table-expand-dialog";
    d.innerHTML =
      '<button class="table-expand-close" type="button" title="Close (Esc)" aria-label="Close">&times;</button>' +
      '<div class="table-expand-body md-typeset"></div>';
    d.querySelector(".table-expand-close").addEventListener("click", () => d.close());
    d.addEventListener("click", (event) => { if (event.target === d) d.close(); });  // the backdrop
    document.body.appendChild(d);
    return d;
  }

  function open(table) {
    const d = dialog();
    const body = d.querySelector(".table-expand-body");
    body.replaceChildren(table.cloneNode(true));
    d.showModal();
    body.scrollTop = 0;
  }

  function addButtons() {
    document.querySelectorAll(".md-typeset table:not([class])").forEach((table) => {
      const wrap = table.closest(".md-typeset__scrollwrap") || table.parentElement;
      if (wrap.querySelector(":scope > .table-expand-button")) return;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "table-expand-button";
      button.title = "Expand table";
      button.setAttribute("aria-label", "Expand table");
      button.textContent = "⤢";  // ⤢
      button.addEventListener("click", () => open(table));
      wrap.classList.add("table-expand-host");
      wrap.appendChild(button);
    });
  }

  // Material's instant navigation swaps pages without a reload; document$ fires on every page.
  if (window.document$) window.document$.subscribe(addButtons);
  else document.addEventListener("DOMContentLoaded", addButtons);
})();
