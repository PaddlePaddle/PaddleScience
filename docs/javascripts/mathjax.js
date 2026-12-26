(function () {
    window.MathJax = {
        tex: {
            inlineMath: [["\\(", "\\)"]],
            displayMath: [["\\[", "\\]"]],
            processEscapes: true,
            processEnvironments: true
        },
        options: {
            ignoreHtmlClass: ".*|",
            processHtmlClass: "arithmatex"
        },
        // The document$ subscription owns typesetting, including the first page.
        startup: {
            typeset: false
        }
    };

    let loading = null;
    let revision = 0;
    let queue = Promise.resolve();

    function loadMathJax() {
        if (window.MathJax.typesetPromise) {
            return window.MathJax.startup.promise;
        }

        if (!loading) {
            loading = new Promise((resolve, reject) => {
                const script = document.createElement("script");
                script.id = "MathJax-script";
                script.src = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js";
                script.async = true;
                script.onload = () => {
                    window.MathJax.startup.promise.then(resolve, reject);
                };
                script.onerror = () => {
                    // A later formula page can retry after a transient CDN failure.
                    loading = null;
                    script.remove();
                    reject(new Error("Failed to load MathJax"));
                };
                // Keep the shared script outside the instant-navigation container.
                document.body.appendChild(script);
            });
        }
        return loading;
    }

    document$.subscribe(() => {
        const current = ++revision;

        // Serialize typesetting and discard work superseded by a newer document.
        queue = queue.then(async () => {
            if (current !== revision) {
                return;
            }

            if (!document.querySelector(".arithmatex")) {
                if (window.MathJax.typesetClear) {
                    window.MathJax.typesetClear();
                }
                return;
            }

            await loadMathJax();
            if (current !== revision || !document.querySelector(".arithmatex")) {
                return;
            }

            window.MathJax.startup.output.clearCache();
            window.MathJax.typesetClear();
            window.MathJax.texReset();
            await window.MathJax.typesetPromise();
        }).catch(error => {
            console.error("MathJax typesetting failed:", error);
        });
    });
})();
