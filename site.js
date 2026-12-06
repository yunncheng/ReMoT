const copyButton = document.querySelector(".button-copy");
const citation = document.querySelector("#bibtex");
const copyStatus = document.querySelector(".copy-status");

if (navigator.clipboard?.writeText) {
  copyButton.hidden = false;

  copyButton.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(citation.textContent);
      copyStatus.textContent = "BibTeX copied.";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(citation);
      copyStatus.textContent = "BibTeX selected. Use your device’s copy command.";
    }
  });
}
