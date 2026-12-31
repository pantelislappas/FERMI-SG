"""Build separate Zenodo data and GitHub software packages without regenerating graphs.

The source is a verified Update 007 collection and must not be modified.
No network upload or DOI registration is performed.
"""
import argparse
import json
import re
from pathlib import Path
import shutil
import zipfile
from fermi_sg.account_model import model_digest
from run import jsonfile
from validate_release import check, readjson, normalize_manifest
from verify_collection import verify_collection, sha256
from verify_public_release import (DATA_PREFIXES,DATA_FILES,DATA_MANIFEST,CODE_MANIFEST,
                                   public_inventory,verify_code,verify_dataset)

ROOT=Path(__file__).resolve().parent
VERSION="0.1.0"
NEW_CODE=("generate_graph.py","verify_public_release.py","prepare_public_release.py","tests/test_public_release.py",
          "release/public_code_readme.md","release/public_dataset_readme.md")
# Every original file is copied from the verified collection's source snapshot,
# never from arbitrary files in the local project's working directory.
SOURCE_FILES=("run.py","validate_release.py","run_scenarios.py","run_experiments.py","run_benchmarks.py",
              "profile_reference.py","fit_population.py","build_dataset.py","verify_collection.py","requirements.txt",
              "fermi_sg/__init__.py","fermi_sg/generator.py","fermi_sg/graph_model.py","fermi_sg/enrichment.py",
              "fermi_sg/analysis.py","fermi_sg/validation.py","fermi_sg/account_model.py",
              "fermi_sg/reference_profile.py","fermi_sg/benchmarks.py","fermi_sg/task_views.py",
              "tests/test_pipeline.py","tests/test_release_portability.py","tests/test_reference_profile.py",
              "tests/test_account_model.py","tests/test_graph_model.py","tests/test_experiments.py",
              "tests/test_benchmarks.py","tests/test_collection.py","metadata/graph_schema.json",
              "metadata/data_dictionary.csv","metadata/scenario_dictionary.csv","metadata/experiment_dictionary.csv",
              "metadata/benchmark_dictionary.csv","metadata/task_view_dictionary.csv","config/default.json",
              "config/experiment_design.json","config/scenarios/star.json","config/scenarios/branching.json",
              "config/scenarios/branching_dag.json","config/scenarios/community_dag.json","release/collection_readme.md")
MIT_TEXT="""MIT License

Copyright (c) {year} {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

def validate_metadata(m,preview=False):
    check(m.get("version")==VERSION,"This exporter supports release 0.1.0")
    check(m.get("dataset_license")=="CC-BY-4.0" and m.get("software_license")=="MIT",
          "Confirmed release licenses are CC BY 4.0 (data) and MIT (code)")
    for f in ("title","software_title"):
        check(isinstance(m.get(f),str) and bool(m[f].strip()),f"Required title: {f}")
    check(type(m.get("copyright_year")) is int and 1900<=m["copyright_year"]<=2200,"Invalid copyright year")
    check(isinstance(m.get("copyright_holder"),str),"Invalid copyright holder")
    creators=m.get("creators")
    check(isinstance(creators,list),"creators must be a list")
    for c in creators:
        for f in ("given_names","family_names"):
            check(isinstance(c.get(f),str) and bool(c[f].strip()),f"Missing creator {f}")
        for f in ("orcid","affiliation"):
            check(isinstance(c.get(f,""),str),f"Invalid creator {f}")
        if c.get("orcid"):check(re.fullmatch(r"https://orcid.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]",c["orcid"]) is not None,"Use full ORCID URL")
    for f in ("github_repository_url","dataset_doi","software_doi","funding_acknowledgement"):
        check(isinstance(m.get(f),str),f"Invalid metadata field: {f}")
    if m["github_repository_url"]:
        check(m["github_repository_url"].startswith("https://github.com/"),"Use a GitHub repository URL")
    for f in ("dataset_doi","software_doi"):
        if m[f]:check(re.fullmatch(r"10\.\d{4,9}/\S+",m[f]) is not None,f"Use a bare DOI for {f}")
    if not preview:
        check(m.get("publication_metadata_confirmed") is True,"Complete and confirm publication_metadata.json, or use --preview")
        check(creators and m["copyright_holder"].strip(),"Real creators and copyright holder required for a publication package")
    return m

def write_cff(folder,m,software,preview):
    """Use JSON-quoted YAML scalars, without requiring PyYAML."""
    title=m["software_title"] if software else m["title"]
    license=m["software_license"] if software else m["dataset_license"]
    vals=["cff-version: 1.2.0",'message: "Please cite this resource using the metadata below."',
          "title: "+json.dumps(title,ensure_ascii=False),"type: "+("software" if software else "dataset"),
          "version: "+json.dumps(m["version"]),"license: "+json.dumps(license)]
    if not m["creators"]:vals.append("authors: []")
    else:
        vals.append("authors:")
        for c in m["creators"]:
            vals.extend(["  - family-names: "+json.dumps(c["family_names"],ensure_ascii=False),
                         "    given-names: "+json.dumps(c["given_names"],ensure_ascii=False)])
            for f in ("orcid","affiliation"):
                if c.get(f):vals.append("    "+f+": "+json.dumps(c[f],ensure_ascii=False))
    doi=m["software_doi"] if software else m["dataset_doi"]
    if doi:vals.append("doi: "+json.dumps(doi))
    if software and m["github_repository_url"]:vals.append("repository-code: "+json.dumps(m["github_repository_url"]))
    name="CITATION_TEMPLATE.cff" if preview else "CITATION.cff"
    (folder/name).write_text("\n".join(vals)+"\n",encoding="utf-8")

def copy_file(src,dst):
    check(src.is_file() and not src.is_symlink(),f"Expected regular file {src.name}")
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)

def source_receipt(source,report_path):
    """Trust prior deep verification only for the exact reverified manifest."""
    if report_path is None:return verify_collection(source,deep=True)
    current=verify_collection(source,deep=False)
    report=readjson(report_path)
    check(report.get("status")=="PASS" and report.get("deep_graph_and_task_views_verified") is True,
          "Deep verification receipt required")
    check(report["collection_manifest_sha256"]==current["collection_manifest_sha256"],"Verification receipt does not match source collection")
    for f in ("graph_datasets","matched_blocks","post_records","edge_records","account_records",
              "cascade_records","collection_files_verified"):
        check(report[f]==current[f],f"Source verification count mismatch: {f}")
    check(report["graph_datasets_deep_verified"]==report["task_view_sets_recomputed"]==current["graph_datasets"],
          "Receipt does not cover every graph and task view")
    return report

def write_archive(folder,path,manifest):
    files=set(public_inventory(folder,manifest,manifest==CODE_MANIFEST))|{manifest}
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for name in sorted(files):z.write(folder/name,name)
    with zipfile.ZipFile(path) as z:
        check(set(z.namelist())==files and z.testzip() is None,"Archive inventory/CRC verification failed")
    return {"name":path.name,"bytes":path.stat().st_size,"sha256":sha256(path)}

def build_public_release(source,out,metadata,verification_report=None,preview=False,archives=True):
    validate_metadata(metadata,preview)
    source=Path(source);out=Path(out)
    check(source.is_dir(),"Missing source collection")
    check(not out.resolve().is_relative_to(source.resolve()) and not source.resolve().is_relative_to(out.resolve()),
          "Choose output outside and separate from original collection")
    check(not out.exists() or (out.is_dir() and not any(out.iterdir())),"Output directory must be empty")
    print("Checking verified source collection; no graph regeneration...",flush=True)
    report=source_receipt(source,verification_report)
    protocol=readjson(source/"collection_protocol.json")
    summary=readjson(source/"collection_summary.json")
    rows=readjson(source/"collection_index.json")
    old_manifest=normalize_manifest(readjson(source/"collection_manifest.json"))
    # Protect the author's intended full publication scope.
    if not preview:
        check(summary["graph_datasets"]==60 and summary["matched_blocks"]==15 and
              summary["total_post_records"]==384000 and summary["total_edge_records"]==445798 and
              summary["total_account_records"]==224000 and summary["total_cascade_records"]==3840 and
              summary["benchmark_tasks_evaluated"]==180 and summary["population_mode"]=="aggregate-informed",
              "Final release requires the complete validated FERMI-SG 60-graph design; use --preview for trials")
    out.mkdir(parents=True,exist_ok=True)
    code=out/"FERMI-SG-code";data=out/"FERMI-SG-dataset";code.mkdir();data.mkdir()
    status="PREVIEW_ONLY" if preview else "PUBLICATION_READY"
    source_hashes={}
    print("Preparing frozen generator source and editable research defaults...",flush=True)
    for name in SOURCE_FILES:
        copy_file(source/"code"/name,code/name)
        source_hashes[name]=sha256(code/name)
        check(source_hashes[name]==old_manifest["code/"+name],f"Frozen source mismatch: {name}")
    for name in NEW_CODE:copy_file(ROOT/name,code/name)
    # The model is exactly the one used in the author's collection, not a local refit.
    model_path=None
    if protocol["population_mode"]=="aggregate-informed":
        model_path=source/rows[0]["graph_path"]/"account_model.json"
        check(model_digest(readjson(model_path))==protocol["population_model_sha256"],"Source model digest mismatch")
        copy_file(model_path,code/"models/account_model.json")
        copy_file(model_path,data/"models/account_model.json")
    software_meta={"package_status":status,"version":metadata["version"],"title":metadata["software_title"],
                   "creators":metadata["creators"],"license":"MIT","model_license":"CC-BY-4.0",
                   "population_mode":protocol["population_mode"],"population_model_sha256":protocol["population_model_sha256"],
                   "source_collection_manifest_sha256":report["collection_manifest_sha256"],
                   "source_code_sha256":source_hashes,"generator_version":protocol["generator_version"],
                   "github_repository_url":metadata["github_repository_url"],"software_doi":metadata["software_doi"],
                   "dataset_doi":metadata["dataset_doi"],"funding_acknowledgement":metadata["funding_acknowledgement"]}
    jsonfile(code/"software_metadata.json",software_meta)
    copy_file(ROOT/"release/public_code_readme.md",code/"README.md")
    (code/"LICENSE").write_text(MIT_TEXT.format(year=metadata["copyright_year"],
                              holder=metadata["copyright_holder"] or "[COMPLETE COPYRIGHT HOLDER BEFORE PUBLICATION]"),encoding="utf-8")
    (code/"MODEL_LICENSE.md").write_text(
        "The fitted parameter file in models/ is distributed under CC BY 4.0, not MIT. "
        "See https://creativecommons.org/licenses/by/4.0/. "
        "The original fitted parameter JSON is preserved exactly; any historical internal-review wording "
        "inside it describes the fitting stage and is superseded by the confirmed release metadata.\n",encoding="utf-8")
    (code/".gitignore").write_text("__pycache__/\n*.py[cod]\n.venv/\n.idea/\noutput/\ngenerated*/\n"
                                  "reference_profile/\npopulation_model/\nfermi_sg_release*/\n",encoding="utf-8")
    (code/".gitattributes").write_bytes(b"* -text\n")
    write_cff(code,metadata,True,preview)
    jsonfile(code/"PUBLICATION_METADATA.json",metadata)
    if preview:(code/"PREVIEW_ONLY.txt").write_text("Not for upload: complete confirmed citation/copyright metadata and rebuild.\n")
    jsonfile(code/CODE_MANIFEST,public_inventory(code,CODE_MANIFEST,True))
    cverify=verify_code(code)
    print("Copying the original graph releases, task views and baselines byte-for-byte...",flush=True)
    for name,d in old_manifest.items():
        if name.startswith(DATA_PREFIXES) or name in DATA_FILES:
            copy_file(source/name,data/name)
    for name in ("collection_protocol.json","collection_summary.json","collection_manifest.json"):
        copy_file(source/name,data/"provenance"/("source_"+name))
    jsonfile(data/"provenance/source_collection_verification.json",report)
    dm={k:summary[k] for k in ("graph_datasets","matched_blocks","total_post_records","total_edge_records",
                              "total_account_records","total_cascade_records","benchmark_tasks_evaluated",
                              "task_view_sets","sizes","scenarios","seeds")}
    dm.update({"title":metadata["title"],"version":metadata["version"],"package_status":status,
               "creators":metadata["creators"],"license":"CC-BY-4.0","dataset_doi":metadata["dataset_doi"],
               "software_doi":metadata["software_doi"],"github_repository_url":metadata["github_repository_url"],
               "funding_acknowledgement":metadata["funding_acknowledgement"],
               "population_mode":protocol["population_mode"],"population_model_sha256":protocol["population_model_sha256"],
               "source_collection_manifest_sha256":report["collection_manifest_sha256"],
               "code_manifest_sha256":cverify["code_manifest_sha256"],
               "original_generator_version":protocol["generator_version"],
               "scope":"Synthetic records, including matched scenario repetitions; no original FERMI CSV records. Not a real social network."})
    jsonfile(data/"dataset_metadata.json",dm)
    copy_file(ROOT/"release/public_dataset_readme.md",data/"README.md")
    # Keep the actual data counts visible in the root README for repository users.
    with (data/"README.md").open("a",encoding="utf-8") as f:
        f.write("\n## This exact release\n\n")
        for label,key in (("Graph releases","graph_datasets"),("Matched blocks","matched_blocks"),
            ("Synthetic post records","total_post_records"),("Directed edge records","total_edge_records"),
            ("Synthetic account records","total_account_records"),("Primary cascade records","total_cascade_records"),
            ("Task evaluations","benchmark_tasks_evaluated")):f.write(f"- {label}: {dm[key]:,}\n")
        f.write(f"\nPackage status: {status}. See dataset_metadata.json for version and citation details.\n")
    (data/"LICENSE").write_text(
        f"{metadata['title']} (version {metadata['version']})\n\n"
        "Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).\n"
        "License terms: https://creativecommons.org/licenses/by/4.0/\n"
        f"Attribution and citation information: {'CITATION_TEMPLATE.cff' if preview else 'CITATION.cff'} and dataset_metadata.json.\n"
        "This license covers the synthetic data and included model parameters; software is licensed separately.\n",
        encoding="utf-8")
    write_cff(data,metadata,False,preview)
    if preview:(data/"PREVIEW_ONLY.txt").write_text("Not for upload: complete confirmed citation/copyright metadata and rebuild.\n")
    jsonfile(data/DATA_MANIFEST,public_inventory(data,DATA_MANIFEST))
    print("Verifying paired dataset/software inventories and unchanged source graph files...",flush=True)
    dverify=verify_dataset(data,deep=False,code_dir=code)
    receipt={"status":"PASS","package_status":status,"source_collection_deep_verified":True,
             "source_collection_manifest_sha256":report["collection_manifest_sha256"],"data":dverify,"code":cverify,
             "archives":None,"upload_performed":False}
    if archives:
        print("Compressing and checking both ZIP archives...",flush=True)
        suffix="preview" if preview else "v"+metadata["version"]
        receipt["archives"]={
            "dataset":write_archive(data,out/f"FERMI-SG-dataset-{suffix}.zip",DATA_MANIFEST),
            "software":write_archive(code,out/f"FERMI-SG-code-{suffix}.zip",CODE_MANIFEST)}
    jsonfile(out/"release_receipt.json",receipt)
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collection",type=Path,required=True)
    p.add_argument("--metadata",type=Path,default=ROOT/"publication_metadata.json")
    p.add_argument("--verification-report",type=Path,help="Prior deep receipt for this exact source manifest")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--preview",action="store_true",help="Allow missing creator/copyright details; mark archives not for upload")
    p.add_argument("--no-archives",action="store_true")
    a=p.parse_args()
    r=build_public_release(a.collection,a.out,readjson(a.metadata),a.verification_report,a.preview,not a.no_archives)
    print(json.dumps(r,indent=2))
