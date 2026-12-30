"""Per-entry choices for build_bib.py. Nothing here supplies bibliographic content from memory:
each item either selects one of the fetched platform records or normalises how a fetched value is printed.

CONFIG[key] may hold
  raw          key under which the raw records were fetched (when the citation key differs)
  src          record to use: 'cvf', 'doi:<doi>', 'arxiv', 'file:<name in bib_raw>'
  type         entry type override
  title        title with corrected capitalisation / markup (the wording must equal the record's)
  authors_from 'arxiv' to take full given names from the arXiv record when the family names agree
  set          fields set from another platform source, with 'set_from' naming that source
  drop         fields of the record that are not printed
"""

# Single-capital proper nouns that sentence-casing must keep.
PROPER = {"Xsens", "Apple", "Kalman", "Markovian"}

# Canonical venue names: id -> (full name, IEEE abbreviation, kind)
VENUE_NAMES = {
    "tog": ("ACM Transactions on Graphics", "ACM Trans. Graph.", "jour"),
    "cgf": ("Computer Graphics Forum", "Comput. Graph. Forum", "jour"),
    "ijcv": ("International Journal of Computer Vision", "Int. J. Comput. Vis.", "jour"),
    "tvcg": ("IEEE Transactions on Visualization and Computer Graphics", "IEEE Trans. Vis. Comput. Graphics", "jour"),
    "ral": ("IEEE Robotics and Automation Letters", "IEEE Robot. Autom. Lett.", "jour"),
    "ijrr": ("The International Journal of Robotics Research", "Int. J. Robot. Res.", "jour"),
    "tiv": ("IEEE Transactions on Intelligent Vehicles", "IEEE Trans. Intell. Veh.", "jour"),
    "tbme": ("IEEE Transactions on Biomedical Engineering", "IEEE Trans. Biomed. Eng.", "jour"),
    "cga": ("IEEE Computer Graphics and Applications", "IEEE Comput. Graph. Appl.", "jour"),
    "tac": ("IEEE Transactions on Automatic Control", "IEEE Trans. Autom. Control", "jour"),
    "neco": ("Neural Computation", "Neural Comput.", "jour"),
    "natcomm": ("Nature Communications", "Nat. Commun.", "jour"),
    "tpami": ("IEEE Transactions on Pattern Analysis and Machine Intelligence",
              "IEEE Trans. Pattern Anal. Mach. Intell.", "jour"),
    "cvpr": ("Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
             "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)", "proc"),
    "cvpr_ieee": ("Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)",
                  "Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)", "proc"),
    "iccv": ("Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)",
             "Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)", "proc"),
    "iccv_ieee": ("Proceedings of the IEEE International Conference on Computer Vision (ICCV)",
                  "Proc. IEEE Int. Conf. Comput. Vis. (ICCV)", "proc"),
    "eccv": ("Proceedings of the European Conference on Computer Vision (ECCV)",
             "Proc. Eur. Conf. Comput. Vis. (ECCV)", "proc"),
    "3dv": ("Proceedings of the International Conference on 3D Vision (3DV)", "Proc. Int. Conf. 3D Vis. (3DV)", "proc"),
    "wacv": ("Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)",
             "Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV)", "proc"),
    "humanoids": ("Proceedings of the IEEE-RAS International Conference on Humanoid Robots (Humanoids)",
                  "Proc. IEEE-RAS Int. Conf. Humanoid Robots (Humanoids)", "proc"),
    "corl": ("Proceedings of the Conference on Robot Learning (CoRL)", "Proc. Conf. Robot Learn. (CoRL)", "proc"),
    "icra": ("Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)",
             "Proc. IEEE Int. Conf. Robot. Autom. (ICRA)", "proc"),
    "ipin": ("Proceedings of the International Conference on Indoor Positioning and Indoor Navigation (IPIN)",
             "Proc. Int. Conf. Indoor Positioning Indoor Navig. (IPIN)", "proc"),
    "aaai": ("Proceedings of the AAAI Conference on Artificial Intelligence", "Proc. AAAI Conf. Artif. Intell.", "proc"),
    "neurips": ("Advances in Neural Information Processing Systems", "Proc. Adv. Neural Inf. Process. Syst.", "proc"),
    "iclr": ("Proceedings of the International Conference on Learning Representations (ICLR)",
             "Proc. Int. Conf. Learn. Representations (ICLR)", "proc"),
    "rss": ("Proceedings of Robotics: Science and Systems (RSS)", "Proc. Robot.: Sci. Syst. (RSS)", "proc"),
    "sca": ("Proceedings of the ACM SIGGRAPH/Eurographics Symposium on Computer Animation (SCA)",
            "Proc. ACM SIGGRAPH/Eurographics Symp. Comput. Animation (SCA)", "proc"),
    "siggraph": ("ACM SIGGRAPH {year} Conference Papers", "Proc. ACM SIGGRAPH Conf. Papers", "proc"),
    "siggraph_asia": ("SIGGRAPH Asia {year} Conference Papers", "Proc. SIGGRAPH Asia Conf. Papers", "proc"),
    "chi": ("Proceedings of the {year} CHI Conference on Human Factors in Computing Systems",
            "Proc. CHI Conf. Hum. Factors Comput. Syst.", "proc"),
    "uist": ("Proceedings of the ACM Symposium on User Interface Software and Technology (UIST)",
             "Proc. ACM Symp. User Interface Softw. Technol. (UIST)", "proc"),
    "mm": ("Proceedings of the ACM International Conference on Multimedia", "Proc. ACM Int. Conf. Multimedia", "proc"),
}

# (regular expression on the venue string of the record, canonical id)
VENUE_RULES = [
    (r"^ACM Transactions on Graphics$", "tog"),
    (r"^Computer Graphics Forum$", "cgf"),
    (r"^International Journal of Computer Vision$", "ijcv"),
    (r"^IEEE Transactions on Visualization and Computer Graphics$", "tvcg"),
    (r"^IEEE Robotics and Automation Letters$", "ral"),
    (r"^The International Journal of Robotics Research$", "ijrr"),
    (r"^IEEE Transactions on Intelligent Vehicles$", "tiv"),
    (r"^IEEE Transactions on Biomedical Engineering$", "tbme"),
    (r"^IEEE Computer Graphics and Applications$", "cga"),
    (r"^IEEE Transactions on Automatic Control$", "tac"),
    (r"^Neural Computation$", "neco"),
    (r"^Nature Communications$", "natcomm"),
    (r"^IEEE Transactions on Pattern Analysis and Machine Intelligence$", "tpami"),
    (r"^\d{4} IEEE/CVF Conference on Computer Vision and Pattern Recognition \(CVPR\)$", "cvpr"),
    (r"^Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition \(CVPR\)$", "cvpr"),
    (r"^Proceedings of the Computer Vision and Pattern Recognition Conference \(CVPR\)$", "cvpr"),
    (r"^\d{4} IEEE Conference on Computer Vision and Pattern Recognition \(CVPR\)$", "cvpr_ieee"),
    (r"^\d{4} IEEE/CVF International Conference on Computer Vision \(ICCV\)$", "iccv"),
    (r"^Proceedings of the IEEE/CVF International Conference on Computer Vision \(ICCV\)$", "iccv"),
    (r"^\d{4} IEEE International Conference on Computer Vision \(ICCV\)$", "iccv_ieee"),
    (r"^Computer Vision - ECCV \d{4}$", "eccv"),
    (r"^\d{4} International Conference on 3D Vision \(3DV\)$", "3dv"),
    (r"^Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision \(WACV\)$", "wacv"),
    (r"^\d{4} IEEE-RAS \d+\w+ International Conference on Humanoid Robots \(Humanoids\)$", "humanoids"),
    (r"^Conference on Robot Learning$", "corl"),
    (r"^The \w+ Annual Conference on Neural Information Processing Systems$", "neurips"),
    (r"^\d{4} IEEE International Conference on Robotics and Automation \(ICRA\)$", "icra"),
    (r"^\d{4} International Conference on Indoor Positioning and Indoor Navigation \(IPIN\)$", "ipin"),
    (r"^Proceedings of the AAAI Conference on Artificial Intelligence$", "aaai"),
    (r"^Advances in Neural Information Processing Systems$", "neurips"),
    (r"^International Conference on Learning Representations$", "iclr"),
    (r"^Proceedings of Robotics: Science and Systems$", "rss"),
    (r"^Eurographics/SIGGRAPH Symposium on Computer Animation$", "sca"),
    (r"^Special Interest Group on Computer Graphics and Interactive Techniques Conference Conference Papers.*$",
     "siggraph"),
    (r"^SIGGRAPH Asia \d{4} Conference Papers$", "siggraph_asia"),
    (r"^Proceedings of the \d{4} CHI Conference on Human Factors in Computing Systems$", "chi"),
    (r"^Proceedings of the \d+\w+ Annual (ACM )?Symposium on User Interface Software and Technology$", "uist"),
    (r"^Proceedings of the \d+\w+ ACM International Conference on Multimedia$", "mm"),
]

CONFIG = {
    # ---- body models, loss and metric references already cited in Method / Experiments
    "Loper_Mahmood_Romero_Pons-Moll_Black_2015": {
        "src": "doi:10.1145/2816795.2818013",
        "title": "SMPL: A Skinned Multi-Person Linear Model",
        "note": "the 2015 TOG article, not the 2023 reprint in Seminal Graphics Papers"},
    "romero2017embodied": {},
    "pavlakos2019expressive": {
        "set": {"author": "Pavlakos, Georgios and Choutas, Vasileios and Ghorbani, Nima and Bolkart, Timo and "
                          "Osman, Ahmed A. A. and Tzionas, Dimitrios and Black, Michael J."},
        "set_from": "author names of the DBLP record conf/cvpr/PavlakosCGBOTB19, as printed on the paper "
                    "(the Crossref record drops one initial of the fifth author)"},
    "lin2017focal": {"src": "doi:10.1109/iccv.2017.324", "authors_from": "arxiv"},
    "lea2017temporal": {
        "set": {"author": "Lea, Colin and Flynn, Michael D. and Vidal, Ren\u00e9 and Reiter, Austin and Hager, Gregory D."},
        "set_from": "author names of the DBLP record conf/cvpr/LeaFVRH17 (the Crossref and arXiv records drop the accent)"},
    # ---- sparse inertial motion capture
    "schepers2018xsens": {
        "src": "file:schepers2018xsens.doi_10.13140_RG.2.2.22099.07205.bib", "type": "techreport",
        "set": {"institution": "Xsens Technologies B.V."}, "set_from": "ResearchGate record of the DOI",
        "drop": ("journal", "booktitle")},
    "slyper2008action": {
        "src": "file:slyper2008action.doi_10.2312_SCA_SCA08_193-199.bib", "type": "inproceedings",
        "set": {"pages": "193--199", "author": "Slyper, Ronit and Hodgins, Jessica K."},
        "set_from": "page range in the DOI / Eurographics Digital Library handle; author names of the DBLP record "
                    "conf/sca/SlyperH08, as printed on the paper"},
    "tautges2011motion": {},
    "vonmarcard2017sparse": {"raw": "von2017sparse", "authors_from": "arxiv"},
    "huang2018deep": {},
    "yi2021transpose": {},
    "PIP": {},
    "jiang2022tip": {},
    "zhang2024dynamic": {},
    "PNP": {},
    "globalpose_2025": {},
    "xiao2024fast": {"set": {"note": "{A}rt. no. 2423"}, "drop": ["pages"],
                     "set_from": "article-number of the Crossref record (IEEE style prints an article number, not a page)"},
    "van2024diffusionposer": {},
    "kim2025probip": {"raw": "kim2025probabilistic"},
    "zhao2026kinest": {},
    "IMUPoser": {},
    "MobilePoser": {},
    "sun2025suitein": {},
    "yi2023egolocate": {},
    "armani2024ultra": {},
    "ren2023lidar": {},
    "guzov2021human": {},
    "xia2025envposer": {},
    "dai2024hmd": {},
    "lee2024mocap": {},
    "liang2023hybridcap": {},
    # ---- human-object interaction capture
    "taheri2020grab": {},
    "bhatnagar2022behave": {},
    "InterCap": {"raw": "huang2024intercap", "src": "doi:10.1007/s11263-024-01984-1",
                 "note": "journal version (IJCV 2024) of the GCPR 2022 paper"},
    "jiang2023full": {},
    "zhang2023neuraldome": {},
    "li2023omghm": {},
    "zhang2024hoim3": {"title": "{HOI-M$^3$}: Capture Multiple Humans and Objects Interaction within Contextual Environment"},
    "zhao2024imhoi": {},
    "lv2024himo": {},
    "liu2025core4d": {},
    "kim2025parahome": {},
    "lu2025humoto": {},
    "xu2025interact": {},
    "wang2025pahoi": {},
    "zhang2025force": {},
    "kogashi2026mmhoi": {},
    "ji2026hiphi": {"src": "file:ji2026hiphi.openreview.bib", "authors_from": "arxiv",
                    "note": "accepted at CoRL 2026 (OpenReview note lTLiSuIBAj, venue 'CoRL 2026 Poster'); "
                            "no proceedings record with pages on 2026-12-19"},
    "krebs2021kit": {},
    "jiang2024scaling": {},
    "liu2022hoi4d": {},
    "fan2023arctic": {},
    "ma2024nymeria": {
        "set": {"author": "Ma, Lingni and Ye, Yuting and Hong, Fangzhou and Guzov, Vladimir and Jiang, Yifeng and "
                          "Postyeni, Rowan and Pesqueira, Luis and Gamino, Alexander and Baiyya, Vijay and Kim, Hyo Jin and "
                          "Bailey, Kevin and Fosas, David S. and Liu, C. Karen and Liu, Ziwei and Engel, Jakob and "
                          "De Nardi, Renzo and Newcombe, Richard"},
        "set_from": "family name 'De Nardi' of the 16th author from his ORCID record 0009-0006-1833-8378 "
                    "(the Crossref record splits it as 'Nardi, Renzo De')"},
    "zhang2022couch": {},
    "hassan2019prox": {"authors_from": "arxiv"},
    "zhang2020phosa": {"raw": "zhang2020perceiving"},
    "xie2022chore": {},
    "xie2023vistracker": {"raw": "xie2023visibility"},
    "petrov2023objectpopup": {"raw": "petrov2023object"},
    "xie2024template": {},
    "nam2024contho": {"raw": "nam2024joint"},
    "xie2025intertrack": {},
    "xie2026cari4d": {},
    "guzov2024ireplica": {"raw": "guzov2024interaction"},
    "petrov2026echo": {"raw": "petrov2025echo"},
    "behrens2025lost": {"src": "doi:10.1109/lra.2025.3544518"},
    "yang2024egochoir": {"src": "file:yang2024egochoir.neurips.bib"},
    "xu2025perceiving": {},
    "pan2023aria": {"note": "last author kept as printed on the paper and in the CVF record, 'Yuheng (Carl) Ren' "
                            "(IEEEtran.bst prints 'Y. C. Ren'); Crossref has 'Yuheng Carl', arXiv and DBLP 'Carl Yuheng'"},
    "wei2026dexhlm": {"src": "file:wei2026dexhlm.openreview.bib",
                      "title": "DexHLM: An Egocentric Dexterous Human Loco-Manipulation Dataset for Humanoids with Tactile Prediction",
                      "note": "accepted at NeurIPS 2026 (OpenReview record 0UDyFy4rIa); "
                              "no proceedings volume or pages on 2026-12-19"},
    "imuhoi2026": {},
    "hsu2026imu4d": {"note": "preprint: the authors' pages announce acceptance at ICLR 2027, but on 2026-12-19 OpenReview "
                             "still lists a submission and no proceedings record exists; switch the entry when one does"},
    # ---- contact estimation and inertial drift
    "woodman2007introduction": {
        "src": "file:woodman2007introduction.doi_10.48456_tr-696.bib", "type": "techreport",
        "set": {"institution": "University of Cambridge, Computer Laboratory", "number": "UCAM-CL-TR-696"},
        "set_from": "publisher and report URL of the DataCite record"},
    "foxlin2005pedestrian": {
        "set": {"author": "Foxlin, Eric"},
        "set_from": "author name of the DBLP record journals/cga/Foxlin05 (the Crossref record carries the initial only)"},
    "skog2010zero": {"title": "Zero-Velocity Detection---{A}n Algorithm Evaluation",
                     "set": {"author": "Skog, Isaac and H\u00e4ndel, Peter and Nilsson, John-Olof and Rantakokko, Jouni"},
                     "set_from": "author names of the OpenAlex record skog2010zero.openalex.json "
                                 "(the Crossref record carries initials only)"},
    "wagstaff2018lstmzupt": {"raw": "wagstaff2018lstm"},
    "chen2018ionet": {
        "set": {"pages": "6468--6476"},
        "set_from": "pagination of the DBLP record conf/aaai/ChenLMT18 (the AAAI and Crossref records carry no pages)"},
    "herath2020ronin": {},
    "liu2020tlio": {},
    "brossard2020aiimu": {"raw": "brossard2020ai", "authors_from": "arxiv"},
    "jayanth2025eqnio": {"src": "file:jayanth2025eqnio.iclr.bib", "drop": ("volume",),
                         "note": "ICLR 2025 proceedings record; the arXiv version lists the authors in another order"},
    "hartley2020contact": {"src": "doi:10.1177/0278364919894385"},
    "bloesch2012state": {"src": "file:bloesch2012state.rss.bib",
                         "title": "State Estimation for Legged Robots -- Consistent Fusion of Leg Kinematics and {IMU}",
                         "set": {"author": "Bloesch, Michael and Hutter, Marco and Hoepflinger, Mark A. and "
                                           "Leutenegger, Stefan and Gehring, Christian and Remy, C. David and Siegwart, Roland"},
                         "set_from": "middle initial of the third author from the title page of the paper "
                                     "(roboticsproceedings.org/rss08/p03.pdf) and the DBLP record conf/rss/BloschHHLGRS12",
                         "note": "official RSS proceedings record; the Crossref record of this DOI truncates the title"},
    "huang2022capturing": {},
    "tripathi2023deco": {},
    "chen2023hot": {},
    "grady2021contactopt": {},
    "zhang2021manipnet": {"title": "ManipNet: Neural Manipulation Synthesis with a Hand-Object Spatial Representation"},
    "laput2016viband": {},
    "rempe2020contact": {},
    "rempe2021humor": {},
    "shin2024wham": {},
    "shimada2020physcap": {},
    "jacobs1991adaptive": {},
    "blom1988interacting": {},
    "farha2019mstcn": {"raw": "farha2019ms", "src": "doi:10.1109/cvpr.2019.00369",
                       "set": {"author": "Abu Farha, Yazan and Gall, J\u00fcrgen"},
                       "set_from": "family name 'Abu Farha' of the first author from his ORCID record 0000-0003-2185-4809 "
                                   "(the Crossref and arXiv records split it as 'Farha, Yazan Abu')"},
    "lin2018bsn": {"src": "doi:10.1007/978-3-030-01225-0_1"},
    "ishikawa2021asrf": {},
    "furnari2021rulstm": {},
}

# Entries written to ref.bib, in this order (set to None to emit every key of CONFIG).
ORDER = None

# Raw records that match an entry by title but are deliberately not used as a reference for it,
# with the reason (checked by hand against the records themselves).
REVIEWED = {
    "pan2023aria": {"pan2023aria.arxiv_2306.06362.bib":
                    "arXiv metadata lists the last author as 'Carl Yuheng Ren'; the published paper and its CVF record "
                    "print 'Yuheng (Carl) Ren', the form used"},
    "zhang2022couch": {"zhang2022couch.arxiv_2205.00541.bib":
                       "arXiv metadata lists Guzov before Starke; the published ECCV record is used"},
    "herath2020ronin": {"herath2020ronin.arxiv_1905.12853.bib":
                        "arXiv version lists Yan first and spells out 'and'; the published ICRA record is used"},
    "jayanth2025eqnio": {"jayanth2025eqnio.arxiv_2408.06321.bib":
                         "arXiv version lists Gehrig before Daniilidis; ICLR proceedings and OpenReview agree on the order used"},
    "hartley2020contact": {"hartley2020contact.doi_10.15607_rss.2018.xiv.050.bib":
                           "another paper: the RSS 2018 conference paper with a different title",
                           "hartley2020contact.arxiv_1805.10410.bib": "another paper: the RSS 2018 conference paper"},
    "bloesch2012state": {"bloesch2012state.doi_10.15607_rss.2012.viii.003.bib":
                         "Crossref metadata of the RSS DOI truncates the title and garbles one author name; the official RSS record is used",
                         "bloesch2012state.doi_10.7551_mitpress_9816.003.0008.bib":
                         "2013 MIT Press book edition of the proceedings (other year and pagination)"},
    "farha2019mstcn": {"farha2019ms.doi_10.1109_tpami.2020.3021756.bib": "another paper: MS-TCN++ (TPAMI)",
                       "farha2019ms.arxiv_2006.09220.bib": "another paper: MS-TCN++ (TPAMI)"},
    "lin2017focal": {"lin2017focal.doi_10.1109_tpami.2018.2858826.bib": "journal version (TPAMI 2020) of the ICCV 2017 paper"},
    "Loper_Mahmood_Romero_Pons-Moll_Black_2015": {
        "Loper_Mahmood_Romero_Pons-Moll_Black_2015.doi_10.1145_3596711.3596800.bib":
        "2023 reprint in Seminal Graphics Papers"},
    "InterCap": {"InterCap.doi_10.1007_978-3-031-16788-1_18.bib": "GCPR 2022 conference version",
                 "huang2024intercap.doi_10.1007_978-3-031-16788-1_18.bib": "GCPR 2022 conference version",
                 "InterCap.arxiv_2209.12354.bib": "arXiv version of the GCPR 2022 paper",
                 "huang2024intercap.arxiv_2209.12354.bib": "arXiv version of the GCPR 2022 paper"},
    "lin2018bsn": {"lin2018bsn.doi_10.1109_iccv.2019.00399.bib": "another paper: BMN (ICCV 2019)"},
    "behrens2025lost": {"behrens2025lost.doi_10.1109_lra.2025.3544518_mm1.bib": "supplementary-material component of the DOI"},
}

# Entries whose family-name boundary was set by hand against the platform records, with the evidence.
# check_bib.py accepts such a difference only when every author keeps exactly the same words.
FAMILY_SPLIT_REVIEWED = {
    "farha2019mstcn": "ORCID 0000-0003-2185-4809 gives the family name 'Abu Farha'; Crossref and arXiv split it as 'Farha, Yazan Abu'",
    "ma2024nymeria": "ORCID 0009-0006-1833-8378 gives the family name 'De Nardi'; Crossref splits it as 'Nardi, Renzo De'",
}
