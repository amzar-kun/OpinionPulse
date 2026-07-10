(function () {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file");
  const fileName = document.getElementById("file-name");
  const form = document.getElementById("csv-form");
  const uploadBtn = document.getElementById("upload-btn");

  if (dropzone && fileInput) {
    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer.files;
      if (files && files.length) {
        fileInput.files = files;
        updateFileName();
      }
    });

    fileInput.addEventListener("change", updateFileName);
  }

  function updateFileName() {
    if (!fileName || !fileInput) return;
    fileName.textContent = fileInput.files?.[0]?.name || "";
  }

  if (form && uploadBtn) {
    form.addEventListener("submit", () => {
      uploadBtn.disabled = true;
      uploadBtn.textContent = "Analyzing…";
    });
  }
})();
