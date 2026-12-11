"""Product from a shop link: page -> product info (images, real dimensions) -> true-to-scale 3D model.

    fetch.py       page download (browser-like HTTP; real headless browser when a site demands JavaScript)
    extract.py     product info from the page (JSON-LD, embedded state, spec tables) + per-site adapters
    dims.py        real dimensions from spec tables / descriptions (TR + EN, mm/cm/m/inch)
    images.py      gallery download, best "product shot" choice, background removal
    proxy.py       instant stand-in model (extruded photo cut-out at the real size)
    generators.py  image -> 3D shape providers (retailer GLB, free HF Spaces, paid APIs when a key is set)
    bake.py        photo projection texture for a generated shape
    normalize.py   +Y up, front +Z, origin on the floor, scaled to the real dimensions, compact GLB
    service.py     the job: fast stage (info + stand-in, seconds) then the 3D model in the background
    store.py       data/products/<id>/ (product.json, model.glb, proxy.glb, images/)
"""
