# Not used. Game maps for the heatmap idea; goes with heat.js. Left for future work: what the map should show is not defined well yet.
def court_maps(E, defense):
    """Per defending team, 2 ft cells: average threat of the offense located there (points), and the same minus expected."""
    out = []; E = E[used(E)]
    for team, d in E.groupby(E["poss_id"].map(defense)):
        g = dict(defense=team, moments=len(d)); C = lambda s: d[[f"{s}_{i}" for i in range(5)]].to_numpy(float).ravel()
        ix, iy = ((C("ox") - 47) // 2).astype(int), (C("oy") // 2).astype(int); ok = (ix >= 0) & (ix < 24) & (iy >= 0) & (iy < 25)
        for k, v in (("threat", C("T")), ("exposure", C("T") - C("T_ep"))):
            z = np.zeros((25, 24)); np.add.at(z, (iy[ok], ix[ok]), v[ok]); g[k] = np.round(gaussian_filter(z / len(d), 0.8), 6).tolist()
        out.append(g)
    return dict(cell_ft=2, x0=47, teams=sorted(out, key=lambda t: t["defense"]))
