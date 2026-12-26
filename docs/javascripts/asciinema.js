(function () {
    const PLAYER_VERSION = "3.19.0";
    const PLAYER_CSS = `https://cdn.jsdelivr.net/npm/asciinema-player@${PLAYER_VERSION}/dist/bundle/asciinema-player.css`;
    const PLAYER_JS = `https://cdn.jsdelivr.net/npm/asciinema-player@${PLAYER_VERSION}/dist/bundle/asciinema-player.min.js`;

    let loading = null;
    const mountedPlayers = new Map();
    const pendingObservers = new Map();

    function loadStylesheet() {
        const existing = document.getElementById("asciinema-player-css");
        if (existing && existing.sheet) {
            return Promise.resolve();
        }
        return new Promise((resolve, reject) => {
            const link = existing || document.createElement("link");
            link.id = "asciinema-player-css";
            link.rel = "stylesheet";
            link.href = PLAYER_CSS;
            link.onload = () => resolve();
            link.onerror = () => {
                link.remove();
                reject(new Error("Failed to load asciinema-player stylesheet"));
            };
            if (!existing) {
                // Keep shared assets outside Zensical's instant-navigation head/container swap.
                document.body.appendChild(link);
            }
        });
    }

    function loadScript() {
        if (window.AsciinemaPlayer && typeof window.AsciinemaPlayer.create === "function") {
            return Promise.resolve(window.AsciinemaPlayer);
        }
        return new Promise((resolve, reject) => {
            const script = document.createElement("script");
            script.id = "asciinema-player-js";
            script.src = PLAYER_JS;
            script.async = true;
            script.onload = () => {
                if (window.AsciinemaPlayer && typeof window.AsciinemaPlayer.create === "function") {
                    resolve(window.AsciinemaPlayer);
                } else {
                    script.remove();
                    reject(new Error("AsciinemaPlayer failed to initialize"));
                }
            };
            script.onerror = () => {
                script.remove();
                reject(new Error("Failed to load asciinema-player script"));
            };
            document.body.appendChild(script);
        });
    }

    function loadAssets() {
        if (!loading) {
            loading = Promise.all([loadStylesheet(), loadScript()])
                .then(([, player]) => player)
                .catch(error => {
                    loading = null;
                    throw error;
                });
        }
        return loading;
    }

    function resolveCastUrl(castName) {
        const script = document.querySelector('script[src*="javascripts/asciinema.js"]');
        if (script && script.src) {
            return new URL(`../casts/${castName}`, script.src).href;
        }
        return `./casts/${castName}`;
    }

    function buildOptions(el) {
        const options = {
            fit: "width",
            theme: "monokai",
            autoPlay: false,
            idleTimeLimit: 2
        };
        if (el.dataset.poster) {
            options.poster = el.dataset.poster;
        }
        if (el.dataset.speed !== undefined && el.dataset.speed !== "") {
            const speed = Number(el.dataset.speed);
            if (!Number.isFinite(speed) || speed <= 0) {
                throw new Error(`Invalid data-speed value: "${el.dataset.speed}"`);
            }
            options.speed = speed;
        }
        return options;
    }

    function observeVisibility(el) {
        if (pendingObservers.has(el)) {
            return;
        }
        const observer = new ResizeObserver(() => {
            if (!document.body.contains(el)) {
                observer.disconnect();
                pendingObservers.delete(el);
                return;
            }
            if (el.offsetWidth > 0) {
                observer.disconnect();
                pendingObservers.delete(el);
                mountOne(el);
            }
        });
        pendingObservers.set(el, observer);
        observer.observe(el);
    }

    function mountOne(el) {
        if (el.dataset.mounted === "true" || mountedPlayers.has(el)) {
            return;
        }
        const castName = el.dataset.cast;
        if (!castName) {
            return;
        }
        if (el.offsetWidth === 0) {
            observeVisibility(el);
            return;
        }

        let options;
        try {
            options = buildOptions(el);
        } catch (error) {
            console.error("Invalid asciinema container config:", error);
            el.textContent = `Terminal recording configuration error (${castName}).`;
            return;
        }

        el.dataset.mounted = "true";
        const castUrl = resolveCastUrl(castName);
        loadAssets()
            .then(player => {
                if (!document.body.contains(el)) {
                    return;
                }
                if (el.offsetWidth === 0) {
                    delete el.dataset.mounted;
                    observeVisibility(el);
                    return;
                }
                el.innerHTML = "";
                const instance = player.create(castUrl, el, options);
                mountedPlayers.set(el, instance);
            })
            .catch(error => {
                delete el.dataset.mounted;
                console.error("Failed to mount asciinema player:", error);
                el.textContent = `Terminal recording unavailable (${castName}).`;
            });
    }

    function cleanupDetached() {
        for (const [el, observer] of pendingObservers.entries()) {
            if (!document.body.contains(el)) {
                observer.disconnect();
                pendingObservers.delete(el);
            }
        }
        for (const [el, instance] of mountedPlayers.entries()) {
            if (!document.body.contains(el)) {
                if (instance && typeof instance.dispose === "function") {
                    instance.dispose();
                }
                mountedPlayers.delete(el);
            }
        }
    }

    function mountAll() {
        cleanupDetached();
        document.querySelectorAll(".asciinema-cast[data-cast]").forEach(mountOne);
    }

    if (typeof document$ !== "undefined" && document$.subscribe) {
        document$.subscribe(mountAll);
    } else if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", mountAll);
    } else {
        mountAll();
    }
})();
