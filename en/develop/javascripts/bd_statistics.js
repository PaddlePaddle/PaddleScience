(function () {
    if (
        location.protocol === "file:" ||
        ["localhost", "127.0.0.1", "::1", "[::1]"].includes(location.hostname)
    ) {
        return;
    }

    var _hmt = (window._hmt = window._hmt || []);
    var initialDocument = true;

    if (typeof document$ !== "undefined" && document$.subscribe) {
        document$.subscribe(function () {
            // hm.js already records the initial, full page load.
            if (initialDocument) {
                initialDocument = false;
                return;
            }
            _hmt.push(["_trackPageview", location.pathname + location.search]);
        });
    }

    if (document.getElementById("baidu-hm")) {
        return;
    }
    var hm = document.createElement("script");
    hm.id = "baidu-hm";
    hm.async = true;
    hm.src = "https://hm.baidu.com/hm.js?0b2ac2d9147125c1ea1c5ec75bd3a253";
    var firstScript = document.getElementsByTagName("script")[0];
    firstScript.parentNode.insertBefore(hm, firstScript);
})();
