(function () {
    const OWNER = 'PaddlePaddle';
    const REPO = 'PaddleScience';
    const CACHE_KEY = `ppsci_contributors_${OWNER}_${REPO}`;

    function renderContributors(container, data) {
        if (!Array.isArray(data) || data.length === 0) {
            return;
        }
        container.innerHTML = '';
        const frag = document.createDocumentFragment();
        data.forEach(contributor => {
            if (!contributor || !contributor.login || !contributor.avatar_url) {
                return;
            }
            const a = document.createElement('a');
            a.href = `https://github.com/${contributor.login}`;
            a.target = '_blank';
            a.rel = 'noopener noreferrer';
            a.title = contributor.login;

            const img = document.createElement('img');
            img.className = 'avatar';
            img.src = contributor.avatar_url;
            img.alt = contributor.login;
            img.loading = 'lazy';
            img.decoding = 'async';
            img.width = 64;
            img.height = 64;

            a.appendChild(img);
            frag.appendChild(a);
        });
        container.appendChild(frag);
    }

    function getStaticDataUrl() {
        const script = document.querySelector('script[src*="javascripts/contributors.js"]');
        if (script && script.src) {
            return new URL('contributors.json', script.src).href;
        }
        return './javascripts/contributors.json';
    }

    async function fetchContributorsData() {
        try {
            const cached = sessionStorage.getItem(CACHE_KEY);
            if (cached) {
                const parsed = JSON.parse(cached);
                if (Array.isArray(parsed) && parsed.length > 0) {
                    return parsed;
                }
            }
        } catch (_) {
            // Ignore storage access errors
        }

        // 1. Prefer build-time static contributors.json (same origin, no GitHub API rate limit)
        try {
            const localResp = await fetch(getStaticDataUrl());
            if (localResp.ok) {
                const localData = await localResp.json();
                if (Array.isArray(localData) && localData.length > 0) {
                    try {
                        sessionStorage.setItem(CACHE_KEY, JSON.stringify(localData));
                    } catch (_) {}
                    return localData;
                }
            }
        } catch (_) {
            // Fall through to live GitHub API
        }

        // 2. Fallback to live GitHub API
        const apiResp = await fetch(
            `https://api.github.com/repos/${OWNER}/${REPO}/contributors?per_page=65&page=1`,
            { headers: { Accept: 'application/vnd.github.v3+json' } }
        );
        if (!apiResp.ok) {
            throw new Error(`HTTP error! status: ${apiResp.status}`);
        }
        const data = await apiResp.json();
        try {
            sessionStorage.setItem(CACHE_KEY, JSON.stringify(data));
        } catch (_) {}
        return data;
    }

    function loadContributors() {
        const container = document.getElementById('contributors');
        if (!container || container.dataset.loaded === 'true') {
            return;
        }
        container.dataset.loaded = 'true';
        fetchContributorsData()
            .then(data => renderContributors(container, data))
            .catch(error => {
                container.dataset.loaded = 'false';
                console.error('Fetching contributors failed:', error);
            });
    }

    if (typeof document$ !== 'undefined' && document$.subscribe) {
        document$.subscribe(loadContributors);
    } else if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', loadContributors);
    } else {
        loadContributors();
    }
})();
