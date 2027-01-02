---
title: "Model asset transformations"
nav_order: 1
parent: "Packaged model assets"
grand_parent: Development
---
<!-- SPDX-License-Identifier: 0BSD -->
# Model Asset Transformations

The source hash is the SHA-256 of the selected blob at AmpliCol revision
`643bc6f99d7b2249af0a85204768df243e612411`, or, for the loop models, of the
file of the upstream distribution that `PROVENANCE.toml` records. The package hash is the SHA-256
after the named deterministic transformation. Files absent from this table are
copied byte-for-byte and have equal source and package hashes in
`PROVENANCE.toml`. `ufo-texname-escape-v1`,
`loop-qcd-qed-sm-ckm21-goldstone-axial-v1`,
`loop-sm-goldstone-counterterms-v1`,
`loop-qcd-qed-sm-goldstone-counterterms-v1` and
`loop-qcd-qed-sm-yukawa-pole-masses-v1` are applied on top of the record's
`base_transformation_id`. `loop-qcd-qed-sm-ckm21-goldstone-axial-v1` is
`ufo-texname-escape-v1` followed by `CKM21` for `CKM11` in the value strings
of `AxialGpUx2D1` and `AxialGmDx1U2`; its records are
`ufo/loop_qcd_qed_sm/parameters.py`, on the issue-1 patch
(`ufomodeldb-issue-1-patch-v1`), and `ufo/loop_qcd_qed_sm_Gmu/parameters.py`,
on the issue-1 patch with the Python 3 conversion
(`ufomodeldb-issue-1-patch-python3-v1`). `ufo-texname-escape-v1` alone is
applied to `ufo/loop_qcd_qed_sm/CT_parameters.py` (base
`verbatim-distribution-file-v1`) and `ufo/loop_qcd_qed_sm_Gmu/CT_parameters.py`
(base `ufomodeldb-issue-1-patch-python3-fold-v1`).

`loop-sm-goldstone-counterterms-v1` adds the QCD R2 and UV counterterms of
`c~ d G+` and `t~ d G+` to `ufo/loop_sm/CT_couplings.py` (base
`loop-sm-r2-gggpgm-normalisation-v1`) and `ufo/loop_sm/CT_vertices.py` (base
`verbatim-distribution-file-v1`), and renames two module bindings to their
objects' names. `loop-qcd-qed-sm-goldstone-counterterms-v1` adds the QCD UV
counterterms of `c~ d G+`, `t~ d G+` and `c~ c H`, puts `V_UV_bxuGm` on `FFS3`,
moves the top mass counterterm from `c_UVuxbGp2EW` and `c_UVcxbGp2EW` to
`c_UVtxdGp2EW` and `c_UVtxsGp2EW`, and fixes four record names and three
binding names, in the `CT_couplings.py` and `CT_vertices.py` of
`ufo/loop_qcd_qed_sm` (base `ufomodeldb-issue-1-patch-v1`) and
`ufo/loop_qcd_qed_sm_Gmu` (base `ufomodeldb-issue-1-patch-python3-v1`).
`tests/unit/loop_goldstone_ct_fix.py` holds the exact edits.

`loop-qcd-qed-sm-yukawa-pole-masses-v1` sets the Yukawa masses of the YUKAWA
block equal to the pole masses of the MASS block where a card set them apart:
`ymt` and `ymb` of `ufo/loop_qcd_qed_sm/restrict_ckm.dat`, `ymt` of
`ufo/loop_qcd_qed_sm/restrict_no_widths.dat` and `ymb` of
`ufo/loop_qcd_qed_sm_Gmu/restrict_ckm.dat` (base
`verbatim-distribution-file-v1`). `tests/unit/loop_yukawa_card_fix.py` holds
the exact edits.

| Package-relative path | Transformation | Source SHA-256 | Package SHA-256 |
|---|---|---|---|
| `json/scalar_gravity/restrict_default.json` | `loader-restriction-card-v1` | `78e536276cfa98a854ea9b418a6de9437da1e21ea258fcc57ba2b20a6a691900` | `78e536276cfa98a854ea9b418a6de9437da1e21ea258fcc57ba2b20a6a691900` |
| `json/scalar_gravity/scalar_gravity.json` | `loader-ufo-full-v1` | `e303fd1c39eb39e7deca5b36099202074a9048da3dbf2a73baf1f43a31648173` | `3bfc81548466ffc464fa72a3469a9c0c8930970bf048c64c43aee13c8e83bd72` |
| `json/scalars/restrict_default.json` | `loader-restriction-card-v1` | `31e30e8bdbdaf4753e361269fcd0294f7d7c82956c0afe66052dd527aa4b864a` | `ffe7759b8efcc86e6d12d3797c2e63a91c18c07de1bace6a51ee02144ecbf218` |
| `json/scalars/scalars.json` | `loader-ufo-full-v1` | `6085cb3b1307bfdf7f3bb709ac1df9354b0cef8b1a3f6316f673fa069c9d9c85` | `ca27b8cc228cd03db57556fc1c40298865a75269bf2744bee8c59c013eb28df7` |
| `json/scalars/scalars_2p_3p.json` | `loader-json-canonical-v1` | `ba4a928f4bf28975ca861c85106559a6d2747326572751eec3448bf67a5f763a` | `0a268a9fc959036e166367155ab2eeca5c52f76927a89245f8964b9b33b2a8b5` |
| `json/sm/restrict_c_mass.json` | `loader-restriction-card-v1` | `6b191f6d0c45a6e91ea867079b1095e37fc4882df1c1380e70312890959dc7a6` | `014e93a779812d9af1d3886143cebc8fd911e92f5f970aee4dfffe01429651f5` |
| `json/sm/restrict_ckm.json` | `loader-restriction-card-v1` | `57f3ffbd0a0784d433bb9b01211299f29dde1ddd0182ee0b1e4a87dc3f2b5c73` | `be8bdca54507167d8ae4b33d0b0b77808052cd841d6fabd26a3d99926d915b99` |
| `json/sm/restrict_default.json` | `loader-restriction-card-v1` | `9d357d17c254595dbf612b66d6b531c982eefb71432835360bbfd8b21dcf454b` | `8fdd48a3624620c1a15bab602f43a41519038cf69d8fef6aeaaaf13a3f1846c1` |
| `json/sm/restrict_lepton_masses.json` | `loader-restriction-card-v1` | `a22a9de56e536cd7c4e4bd4707f5f95d3255fb0dffd49d9567ec9a659576bb76` | `3d9fe3095907cef03f889bd95b9630a2f836d70244f1b450cfd5d2764913531b` |
| `json/sm/restrict_no_b_mass.json` | `loader-restriction-card-v1` | `2ca10cc1e02b34f226db983da9a787659257003e6d84001204389e8aef03dfa5` | `82d2fbc06f9d0b7daaed56673912d920ca459f435e9083deed2f4b716c2f4a30` |
| `json/sm/restrict_no_masses.json` | `loader-restriction-card-v1` | `9bc6bba7b940da83484e5f43346ba202333669aaca578dfa110ed3fbc17514b8` | `f925921df1b66f010cd6f8cd348b5f4728ba37678e0733d8618cef3f2b4e610e` |
| `json/sm/restrict_no_tau_mass.json` | `loader-restriction-card-v1` | `7560d6890d7cd26532f28865fb8f4092ffcbf49c54fa7a16e921e6b08c3f43e3` | `a26603f4f3572309dc7ce2f23295d5a8aec61d2f3c42a017341245e459648478` |
| `json/sm/restrict_no_widths.json` | `loader-restriction-card-v1` | `9002d18be203c34418a3966f7cedc5d20844c317c55906efca32f51a38f1f183` | `fdc03507f82a3d98571b97ba0ab34f712dc0eb02b101f8308b96c6ab8490c08c` |
| `json/sm/restrict_zeromass_ckm.json` | `loader-restriction-card-v1` | `2173adc123ef202816d56e20772747f8a513ce9294635e099fdbe4832329944d` | `b8b4376c82f9486266283a383a0347ec42498296180d92249e2e7a772e1a7e1a` |
| `json/sm/sm.json` | `sm-standard-ufo-spinor-order-v1` | `684f75c88c7faf6832e9e8122970ec5fe98b9cd30bc989b7f8e1818c327fe165` | `c1222e3b70b71804e5212e994a3b76e2f098f7fc3ba1693c9f9c65578d7e3e00` |
| `json/sm/sm_wrapped_indices.json` | `sm-standard-ufo-spinor-order-v1` | `b4221a0985ad5c6987c325a75012a3231995c604e44ad543d0b1ead22eb19404` | `e1ee0059f3fc534c462e98c358249acbce0a711171fcbfe41720a9a1f24b2933` |
| `ufo/sm/lorentz.py` | `sm-standard-ufo-spinor-order-v1` | `cd578c286b038dd3daae396ebd1515cf36d8089b63a1d20247d2b797054b162b` | `1f13e8b63e2ecf428e2875e14bc6901ce49952e1cf2b18ea9934c8d4264e3559` |
| `ufo/scalar_gravity/parameters.py` | `scalar-gravity-static-defaults-v1` | `68de6a8ab6ecb1f358a13954be99597bb30665d1e195b7395f8faf405bd8657e` | `01b0477e0b0e352f968a6d1bfd1e9724c505adc6dd5c1d39dd08e9da97cd9f00` |
| `ufo/scalars/parameters.py` | `scalar-static-defaults-v1` | `7620698c89ec9a87eb11177f682627e9a334222d42b378c18e111b866f7c3ad0` | `7b11a9b1d84126d31f58d5c4752ea0fe0921074bfcb338ecd6ef4d2ad7da89a7` |
| `ufo/loop_qcd_qed_sm/CT_couplings.py` | `loop-qcd-qed-sm-goldstone-counterterms-v1` | `88f01dc11a77a7c5963d6a56f7a117fa9cc0f5dadfdf5a2636624b9d06a126d5` | `b9071fddeaeecc14ed3c95d3d10e44b92f83b2237b33486a0d05e4a6e7c8bb15` |
| `ufo/loop_qcd_qed_sm/CT_parameters.py` | `ufo-texname-escape-v1` | `7c55d3d6f0de20a3e5c7a69312e9fe2d75830bad0d9865abc538c5f988816950` | `8cd5039e7fa25708df6b6133a863a8bf02ce331f80f025dd44af1570538cf4e8` |
| `ufo/loop_qcd_qed_sm/CT_vertices.py` | `loop-qcd-qed-sm-goldstone-counterterms-v1` | `25ead2c027d8f52860d51cb22379924022258af648b3f66243a4e3d4ee5bbc70` | `96fc8273e72537fbdd96fcf14fd64c62c48e12a8c8f893fcae0bd39b90925a53` |
| `ufo/loop_qcd_qed_sm/parameters.py` | `loop-qcd-qed-sm-ckm21-goldstone-axial-v1` | `df33fa4fb8bc8f3ea1028686cd9bf5194dc4370053d3dee43fa1fd1ae09c01ec` | `f1162db6525a02e027e5f381cab15b72dcc9ba5114d164149cb20958fe471707` |
| `ufo/loop_qcd_qed_sm/restrict_ckm.dat` | `loop-qcd-qed-sm-yukawa-pole-masses-v1` | `fe132176c9ec9f2535020c5323dbc71af1aec27c349b6f3e391e424e14d779e4` | `0f54d82bfd71dfe7ace6db1436e723afbe8aa73835017d7eee6286d51790da68` |
| `ufo/loop_qcd_qed_sm/restrict_no_widths.dat` | `loop-qcd-qed-sm-yukawa-pole-masses-v1` | `cadee0f811007a01079b62cfcf54e9331fc0084e50e4b725989e123f41a6b62a` | `1582175527c269adc2bdc58078588e8daf751e3d186d1c9b6ac80a1bd6df0461` |
| `ufo/loop_qcd_qed_sm_Gmu/CT_couplings.py` | `loop-qcd-qed-sm-goldstone-counterterms-v1` | `9566aa3d8f8058d7a0a6f2fdf1812f73a6839ebea0ac0248edd1310a6868d7a8` | `63361c60c30b344402891f0235431e9d46905592a004f2d14539124bf4277455` |
| `ufo/loop_qcd_qed_sm_Gmu/CT_parameters.py` | `ufo-texname-escape-v1` | `275cd4426af5b7b0fe51b34fece99427d9ad02b9916aa8e7c3e80652b8feb18e` | `9d46bbd7f8c05e22c6412082127d24c08b478376bdea8e8df5bc0b661604b775` |
| `ufo/loop_qcd_qed_sm_Gmu/CT_vertices.py` | `loop-qcd-qed-sm-goldstone-counterterms-v1` | `e2db355896f0eb04583664fb1ca3524cfac005e1cf60f2daed656f04ae6de1fc` | `df96dbfcaa1890067960f5ae438ce1e9ea5cc4e92416cd1023549baeb1c4d9f8` |
| `ufo/loop_qcd_qed_sm_Gmu/__init__.py` | `ufo-python3-conversion-v1` | `ca8a02ea44a156bcfc693f091db0543cb5d934edf88ec54cd173c015d6739c17` | `aec688f85cfbf4e6e90642172c210daee9ff095ca6049dacbf3307499e8c6da2` |
| `ufo/loop_qcd_qed_sm_Gmu/coupling_orders.py` | `ufo-python3-conversion-v1` | `d691ddb0315c70991cc248c5f6eb32572326f06fd9583556234944acde36c5d1` | `080463b2eb5fff0912e5e7c1599a9ca431b0fbc9f8509194ec58b4ea8f169fe5` |
| `ufo/loop_qcd_qed_sm_Gmu/couplings.py` | `ufo-python3-conversion-v1` | `a650df30e63c2295bd1c50c375b4f3a2c4b6f223662b85307d8cb4760b39d72d` | `6cd9bbd86425d1b76b9c2e93f8f0fc424600b3ace721bcb89ad5c8c8bdc380e5` |
| `ufo/loop_qcd_qed_sm_Gmu/function_library.py` | `ufo-python3-conversion-v1` | `386190df018e0ee351a4a973b7f0bf1b285a63e4bdbac51fa615581e86fc70d1` | `c9bbfebc28e671d1b9066f4417afc05b08298f40cb4120614ced5cc56fbde751` |
| `ufo/loop_qcd_qed_sm_Gmu/lorentz.py` | `ufo-python3-conversion-v1` | `128bc035e18636ba7984e3dd2460393f2cf40dc64f252ca496a08a40c679e0cc` | `149512bd03c370d7a5affb395b89b0b327bc630c83de16e255fa1d3e47042669` |
| `ufo/loop_qcd_qed_sm_Gmu/object_library.py` | `ufo-python3-conversion-v1` | `7ef5319521b1aeee2e4a72c133a1e15b2f9ff4eb17eef0eed306e1f28825cc92` | `af45adfc62c07fc059866598f7b9f0ce840ac4785ce114e5315514ef0b4e9d1b` |
| `ufo/loop_qcd_qed_sm_Gmu/parameters.py` | `loop-qcd-qed-sm-ckm21-goldstone-axial-v1` | `02e551e6243ceef645178b67582a8799b4de9854abc9feba920528fe581f2cb2` | `de9fa4652be43990fe45f2330c32faea2821339107345d81ea278ce4186620b5` |
| `ufo/loop_qcd_qed_sm_Gmu/particles.py` | `ufo-python3-conversion-v1` | `1e9377aede7df810eae946c66ea09f131b1d88209393c0b97ab2ed141c99f17f` | `ef86a726b58fa35e37ab2e8fe87345bc65aefca91289a6a7864f2a0967c1570c` |
| `ufo/loop_qcd_qed_sm_Gmu/restrict_ckm.dat` | `loop-qcd-qed-sm-yukawa-pole-masses-v1` | `0567a57668a8247596e0640e66a4cfaac36c17eb6afadeeea3d5d28b4e944203` | `db22bf8de8dd6ad17d995d01642b243fba938347b4fdfb41202d78d2d438b7d6` |
| `ufo/loop_qcd_qed_sm_Gmu/restrict_with_b_mass.dat` | `ufomodeldb-issue-1-patch-v1` | `3bea4eed72974262b66d706afa8899568fddd2a1fb1436e94369739eb9525028` | `c5c31234c0dfc9e2c0023115a8044be7d57b3458be25d5183c5f762557bc1a21` |
| `ufo/loop_qcd_qed_sm_Gmu/vertices.py` | `ufo-python3-conversion-v1` | `179bcea617b52ecef42fcb869d305060e34e57c6a965518cbabdcd89988791df` | `5e01c0eba0c8134b405e1dcd7fe1935f38286bd3727615962ecf42bb05ecaf68` |
| `ufo/loop_qcd_qed_sm_Gmu/write_param_card.py` | `ufo-python3-conversion-v1` | `2ea383242778c2e48e1c5c1dd053a81da276ac91d63cee8b4d559a9f70ff3ee9` | `a65665a7b860157f1945ecd0ae78c7609876f290f2d1bdcc53dcd72d25fd8695` |
| `ufo/loop_sm/CT_couplings.py` | `loop-sm-goldstone-counterterms-v1` | `ec0ab5fab1d693e246284c1d82d9ef5219b274dedb909bdd3f6187cbc1ed7b02` | `0abc21a842bbe81ba485423e67d1923c9b059e10e5d0ee42e5778fe30e036749` |
| `ufo/loop_sm/CT_vertices.py` | `loop-sm-goldstone-counterterms-v1` | `6f125c6cffdd94491fb6167411b23700468663d46c60cee90cdb675ad5659b0f` | `3076f0a8d5e06fcd276dc8a11ce8314eeeb92270e5a6c6c1cfc6e041f3d5ad41` |

## Standard UFO Spinor Order

The upstream SM Lorentz structures index each fermion pair in the reverse of
the standard UFO order, e.g. `FFV1 = Gamma(3,1,2)` instead of MadGraph's
`Gamma(3,2,1)`, and the importer compensated for it, which made standard UFO
models wrong for off-shell fermion lines. `sm-standard-ufo-spinor-order-v1`
swaps the two fermion legs in the spinor slots of `ufo/sm/lorentz.py` and of
the serialized JSON structures, so that they match the MadGraph SM; the
importer reads the standard order.

## Serialized Model Shape

The regenerated unrestricted JSON models have these stable counts:

| File | Particles | Vertices | Couplings | Lorentz structures |
|---|---:|---:|---:|---:|
| `sm.json` | 43 | 153 | 108 | 22 |
| `sm_wrapped_indices.json` | 43 | 153 | 108 | 22 |
| `scalars.json` | 3 | 276 | 1 | 8 |
| `scalars_2p_3p.json` | 3 | 16 | 1 | 2 |
| `scalar_gravity.json` | 4 | 11 | 14 | 8 |

The historical wrapped SM JSON contained default-restricted counts while its
serialized restriction field was unset. Regeneration makes it a complete,
unrestricted wrapped-index model, consistent with its package name and the
complete-model release requirement.
