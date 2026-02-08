"""Data loaders for medical QA datasets."""

import json
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class DataSample:
    """A single data sample for evaluation."""
    id: str
    question: str
    options: dict[str, str]
    answer: str
    answer_idx: str
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    def format_question(self) -> str:
        """Format question with options for LLM input."""
        options_text = "\n".join(
            f"{k}. {v}" for k, v in sorted(self.options.items())
        )
        return f"{self.question}\n\nOptions:\n{options_text}"


def load_medqa(
    data_path: str,
    sample_size: Optional[int] = None,
    seed: int = 42
) -> list[DataSample]:
    """Load MedQA dataset.

    Args:
        data_path: Path to the JSONL file
        sample_size: Number of samples to load (None for all)
        seed: Random seed for sampling

    Returns:
        List of DataSample objects
    """
    samples = []
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(f"MedQA data not found at {data_path}")

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            data = json.loads(line)
            sample = DataSample(
                id=f"medqa_{idx}",
                question=data["question"],
                options=data["options"],
                answer=data["answer"],
                answer_idx=data["answer_idx"],
                metadata={"meta_info": data.get("meta_info", "")}
            )
            samples.append(sample)

    if sample_size and sample_size < len(samples):
        random.seed(seed)
        samples = random.sample(samples, sample_size)

    return samples


def load_medbullets(
    data_path: str,
    sample_size: Optional[int] = None,
    seed: int = 42
) -> list[DataSample]:
    """Load MedBullets dataset.

    Args:
        data_path: Path to the JSON file
        sample_size: Number of samples to load (None for all)
        seed: Random seed for sampling

    Returns:
        List of DataSample objects
    """
    samples = []
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(f"MedBullets data not found at {data_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Parse the columnar format (uses opa, opb, opc, opd)
    questions = data.get("question", {})
    answers = data.get("answer", {})
    answer_idxs = data.get("answer_idx", {})
    options_a = data.get("opa", data.get("A", {}))
    options_b = data.get("opb", data.get("B", {}))
    options_c = data.get("opc", data.get("C", {}))
    options_d = data.get("opd", data.get("D", {}))

    for idx in questions.keys():
        options = {}
        if idx in options_a:
            options["A"] = options_a[idx]
        if idx in options_b:
            options["B"] = options_b[idx]
        if idx in options_c:
            options["C"] = options_c[idx]
        if idx in options_d:
            options["D"] = options_d[idx]

        answer = answers.get(idx, "")
        # Use provided answer_idx if available, otherwise find by matching
        answer_idx = str(answer_idxs.get(idx, "")) if idx in answer_idxs else ""

        # Map numeric index to letter if needed (0->A, 1->B, etc.)
        if answer_idx.isdigit():
            answer_idx = chr(ord("A") + int(answer_idx))

        # If still no answer_idx, find by matching answer text
        if not answer_idx:
            for key, val in options.items():
                if val == answer:
                    answer_idx = key
                    break

        if not options or not answer_idx:
            continue

        sample = DataSample(
            id=f"medbullets_{idx}",
            question=questions[idx],
            options=options,
            answer=answer,
            answer_idx=answer_idx,
            metadata={"link": data.get("link", {}).get(idx, "")}
        )
        samples.append(sample)

    if sample_size and sample_size < len(samples):
        random.seed(seed)
        samples = random.sample(samples, sample_size)

    return samples


def load_ddxplus(
    data_dir: str,
    sample_size: Optional[int] = None,
    seed: int = 42
) -> list[DataSample]:
    """Load DDXPlus dataset.

    Args:
        data_dir: Path to the DDXPlus directory
        sample_size: Number of samples to load (None for all)
        seed: Random seed for sampling

    Returns:
        List of DataSample objects
    """
    import ast

    samples = []
    data_path = Path(data_dir)

    # Load conditions mapping
    conditions_path = data_path / "release_conditions.json"
    evidences_path = data_path / "release_evidences.json"
    patients_path = data_path / "release_test_patients.csv"

    if not conditions_path.exists():
        raise FileNotFoundError(f"DDXPlus conditions not found at {conditions_path}")

    with open(conditions_path, "r", encoding="utf-8") as f:
        conditions = json.load(f)

    # Create condition name mapping
    condition_names = {k: v["cond-name-eng"] for k, v in conditions.items()}

    # Load evidences for symptom text lookup
    evidence_data = {}
    if evidences_path.exists():
        with open(evidences_path, "r", encoding="utf-8") as f:
            evidence_data = json.load(f)

    def parse_evidence_to_symptom(evidence_code: str) -> str:
        """Convert evidence code to readable symptom text."""
        # Parse format: E_53 or E_54_@_V_112
        parts = evidence_code.split("_@_")
        evidence_id = parts[0]  # e.g., "E_53" or "E_54"
        value_id = parts[1] if len(parts) > 1 else None  # e.g., "V_112"

        evidence_info = evidence_data.get(evidence_id, {})
        question = evidence_info.get("question_en", "")

        if not question:
            return ""

        # For categorical evidences with values, use the value meaning directly
        if value_id and "value_meaning" in evidence_info:
            value_meaning = evidence_info["value_meaning"].get(value_id, {})
            value_text = value_meaning.get("en", "")
            if value_text and value_text.lower() not in ["nowhere", "n/a", "na", ""]:
                # Handle different types of symptoms based on question type
                q_lower = question.lower()
                if "characterize" in q_lower:
                    # Pain characterization: "burning pain", "sharp pain"
                    return f"{value_text} pain"
                elif "pain somewhere" in q_lower or "where is the pain" in q_lower:
                    # Pain location: "pain in chest"
                    return f"pain in {value_text}"
                elif "radiate" in q_lower:
                    # Pain radiation: "pain radiating to arm"
                    return f"pain radiating to {value_text}"
                elif "intense" in q_lower or "scale of" in q_lower:
                    # Pain intensity - skip these as less informative
                    return ""
                else:
                    # Generic value-based symptom
                    return value_text

        # Convert question to concise symptom description
        symptom = question.replace("?", "").strip()

        # Map common questions to symptom descriptions
        symptom_mappings = {
            "Do you have a fever": "fever",
            "Do you have a cough": "cough",
            "Do you have a runny nose": "runny nose",
            "Do you have a sore throat": "sore throat",
            "Do you have difficulty breathing": "difficulty breathing",
            "Do you have chest pain": "chest pain",
            "Do you have abdominal pain": "abdominal pain",
            "Do you have a headache": "headache",
            "Do you have nausea": "nausea",
            "Do you have vomiting": "vomiting",
            "Do you have diarrhea": "diarrhea",
            "Do you have fatigue": "fatigue",
            "Do you have pain somewhere, related to your reason for consulting": "pain",
            "Do you live with 4 or more people": "crowded living conditions",
            "Do you attend or work in a daycare": "daycare exposure",
            "Do you work in health care": "healthcare worker",
            "Do you have swollen or painful lymph nodes": "swollen lymph nodes",
            "Have you recently had a loss of appetite": "loss of appetite",
            "Have you lost weight recently": "weight loss",
            "Do you have any lesions, redness or problems on your skin": "skin problems",
            "Have you noticed any unusual vaginal discharge": "vaginal discharge",
            "Do you have pain that increases with movement": "pain with movement",
            "Do you smoke cigarettes": "smoker",
        }

        # Try exact match first
        for q_pattern, symp in symptom_mappings.items():
            if symptom.startswith(q_pattern):
                return symp

        # Remove common question prefixes
        prefixes = [
            "Do you have ", "Have you ", "Are you ", "Did you ", "Does ",
            "Is the ", "Is your ", "Do you feel ", "Are there ", "Have you been ",
            "Have you ever ", "Do you ", "Were you ", "Has ", "Had ",
        ]
        for prefix in prefixes:
            if symptom.startswith(prefix):
                symptom = symptom[len(prefix):]
                break

        # Clean up common verbose patterns
        symptom = symptom.replace(" (either felt or measured with a thermometer)", "")
        symptom = symptom.replace(", related to your reason for consulting", "")

        # Truncate overly long symptoms
        if len(symptom) > 50:
            symptom = symptom[:47] + "..."

        return symptom

    # Load patient data
    if not patients_path.exists():
        raise FileNotFoundError(f"DDXPlus patients not found at {patients_path}")

    with open(patients_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            # Parse evidences safely
            try:
                evidences = ast.literal_eval(row.get("EVIDENCES", "[]"))
            except (ValueError, SyntaxError):
                evidences = []

            # Convert evidence codes to readable symptoms (take up to 8 key symptoms)
            symptoms_list = []
            for e in evidences[:8]:
                symptom = parse_evidence_to_symptom(e)
                if symptom and symptom not in symptoms_list:
                    symptoms_list.append(symptom)
            symptoms = "; ".join(symptoms_list[:6])  # Limit to 6 unique symptoms

            # Get differential diagnosis options
            try:
                differential = ast.literal_eval(row.get("DIFFERENTIAL_DIAGNOSIS", "[]"))
            except (ValueError, SyntaxError):
                differential = []

            pathology = row.get("PATHOLOGY", "")

            # Create options: ensure correct answer is always included
            # Strategy: Use top 3 differentials + correct answer if not in top 3
            options = {}
            answer_idx = ""
            correct_in_top = False

            # Check if correct answer is in top 4
            for cond_id, prob in differential[:4]:
                if cond_id == pathology:
                    correct_in_top = True
                    break

            if correct_in_top:
                # Use top 4 as normal
                for i, (cond_id, prob) in enumerate(differential[:4]):
                    letter = chr(ord("A") + i)
                    cond_name = condition_names.get(cond_id, cond_id)
                    options[letter] = cond_name
                    if cond_id == pathology:
                        answer_idx = letter
            else:
                # Use top 3 + correct answer as option D
                for i, (cond_id, prob) in enumerate(differential[:3]):
                    letter = chr(ord("A") + i)
                    cond_name = condition_names.get(cond_id, cond_id)
                    options[letter] = cond_name

                # Add correct answer as option D
                options["D"] = condition_names.get(pathology, pathology)
                answer_idx = "D"

            if not options or not answer_idx:
                continue

            # Format sex for readability
            sex = row.get("SEX", "patient")
            sex_text = "male" if sex == "M" else "female" if sex == "F" else sex

            question = f"A {row.get('AGE', 'unknown age')} year old {sex_text} presents with: {symptoms}. What is the most likely diagnosis?"

            sample = DataSample(
                id=f"ddxplus_{idx}",
                question=question,
                options=options,
                answer=condition_names.get(pathology, pathology),
                answer_idx=answer_idx,
                metadata={
                    "age": row.get("AGE"),
                    "sex": row.get("SEX"),
                    "pathology": pathology
                }
            )
            samples.append(sample)

            if sample_size and len(samples) >= sample_size * 2:
                break

    if sample_size and sample_size < len(samples):
        random.seed(seed)
        samples = random.sample(samples, sample_size)

    return samples


def load_symcat(
    data_path: str,
    sample_size: Optional[int] = None,
    seed: int = 42
) -> list[DataSample]:
    """Load SymCAT dataset.

    Args:
        data_path: Path to the JSONL file
        sample_size: Number of samples to load (None for all)
        seed: Random seed for sampling

    Returns:
        List of DataSample objects
    """
    samples = []
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(f"SymCAT data not found at {data_path}")

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Extract symptoms - format: "symptom1:score::::::score;symptom2:score::::::score"
            symptoms_raw = data.get("Symptoms", data.get("symptoms", ""))
            if isinstance(symptoms_raw, str):
                # Parse "symptom:score::::::score;..." format
                symptoms = []
                for part in symptoms_raw.split(";"):
                    if ":" in part:
                        symptom_name = part.split(":")[0].strip()
                        # Extract score if available
                        parts = part.split(":")
                        score = parts[-1] if len(parts) > 1 else ""
                        if symptom_name:
                            if score and score.isdigit():
                                symptoms.append(f"{symptom_name}({score})")
                            else:
                                symptoms.append(symptom_name)
            elif isinstance(symptoms_raw, list):
                symptoms = symptoms_raw
            else:
                symptoms = []

            # Get condition/pathology
            condition = data.get("PATHOLOGY", data.get("condition", data.get("label", "")))
            options = data.get("Options", data.get("options", {}))

            if not options or not condition:
                continue

            # Build question with patient demographics
            age = data.get("Age", data.get("age", "unknown"))
            gender = data.get("Gender", data.get("gender", ""))
            race = data.get("Race", data.get("race", ""))
            ethnicity = data.get("Ethnicity", data.get("ethnicity", ""))

            symptoms_text = ", ".join(symptoms[:5]) if symptoms else "various symptoms"

            # Format gender
            if gender == "M":
                gender_text = "male"
            elif gender == "F":
                gender_text = "female"
            else:
                gender_text = gender

            # Build demographics string
            demo_parts = []
            if race:
                demo_parts.append(f"Race: {race}")
            if ethnicity:
                demo_parts.append(f"Ethnicity: {ethnicity}")
            demo_str = ", ".join(demo_parts)

            question = f"A {age}-year-old {gender_text} patient presents with the following findings:\n"
            if demo_str:
                question += f"{demo_str}\n"
            question += f"With {len(symptoms)} symptoms: {symptoms_text}\n"
            question += "Which option is most likely?"

            # Find answer_idx
            answer_idx = ""
            for key, val in options.items():
                if val == condition:
                    answer_idx = key
                    break

            if not answer_idx:
                continue

            sample = DataSample(
                id=f"symcat_{idx}",
                question=question,
                options=options,
                answer=condition,
                answer_idx=answer_idx,
                metadata={
                    "symptoms": symptoms,
                    "age": age,
                    "gender": gender,
                    "race": race,
                    "ethnicity": ethnicity
                }
            )
            samples.append(sample)

            if sample_size and len(samples) >= sample_size * 2:
                break

    if sample_size and sample_size < len(samples):
        random.seed(seed)
        samples = random.sample(samples, sample_size)

    return samples


def load_pubmedqa(
    data_dir: Optional[str] = None,
    sample_size: Optional[int] = None,
    seed: int = 42,
    use_hf: bool = True
) -> list[DataSample]:
    """Load PubMedQA dataset from Hugging Face or local files.

    PubMedQA is a biomedical research QA dataset with yes/no/maybe answers.
    Each instance contains a question (research article title), context (abstract),
    and a final_decision (yes/no/maybe).

    Args:
        data_dir: Path to the PubMedQA directory (used only if use_hf=False)
        sample_size: Number of samples to load (None for all)
        seed: Random seed for sampling
        use_hf: If True, load from Hugging Face (qiaojin/PubMedQA), else from local files

    Returns:
        List of DataSample objects
    """
    samples = []
    print("进入pubmedqa")
    # Standard options for PubMedQA
    options = {"A": "yes", "B": "no", "C": "maybe"}
    answer_map = {"yes": "A", "no": "B", "maybe": "C"}

    if use_hf:
        # Load from Hugging Face
        from datasets import load_dataset
        
        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled")
        # Process each split (train/validation/test)
        for split_name in ds.keys():
            dataset = ds[split_name]
            
            for idx, entry in enumerate(dataset):
                # Get question and context
                question_text = entry.get("question", "")
                context = entry.get("context", "")
                
                # Get answer
                final_decision = entry.get("final_decision", "")
                
                if not final_decision or not question_text:
                    continue
                
                answer_idx = answer_map.get(final_decision.lower(), "")
                if not answer_idx:
                    continue
                
                # Format the question with context
                full_question = f"{question_text}\n\nContext: {context}..."  # Truncate long contexts
                
                sample = DataSample(
                    id=f"pubmedqa_{split_name}_{idx}",
                    question=full_question,
                    options=options.copy(),
                    answer=final_decision.lower(),
                    answer_idx=answer_idx,
                    metadata={
                        "split": split_name,
                        "pubmed_id": entry.get("pubmed_id", ""),
                        "long_answer": entry.get("long_answer", "")
                    }
                )
                samples.append(sample)
    else:
        # Load from local files (original implementation)
        if data_dir is None:
            raise ValueError("data_dir must be provided when use_hf=False")
        
        data_path = Path(data_dir)

        # Try different file patterns
        pqa_files = [
            data_path / "ori_pqal.json",      # 61.2k unlabeled (has ground truth)
            data_path / "ori_pqaa.json",      # 1k expert-annotated
            data_path / "pubmedqa.json",      # Alternative name
            data_path / "test.json",          # Test set
        ]

        data_file = None
        for f in pqa_files:
            if f.exists():
                data_file = f
                break

        if data_file is None:
            raise FileNotFoundError(
                f"PubMedQA data not found in {data_dir}. "
                f"Expected one of: ori_pqal.json, ori_pqaa.json, pubmedqa.json"
            )

        # Load ground truth if available
        ground_truth = {}
        gt_path = data_path / "test_ground_truth.json"
        if gt_path.exists():
            with open(gt_path, "r", encoding="utf-8") as f:
                ground_truth = json.load(f)

        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for pmid, entry in data.items():
            # Get question and context
            question_text = entry.get("QUESTION", "")
            contexts = entry.get("CONTEXTS", [])
            labels = entry.get("LABELS", [])

            # Build context from abstract sections
            context_parts = []
            for i, ctx in enumerate(contexts):
                label = labels[i] if i < len(labels) else ""
                if label:
                    context_parts.append(f"[{label}] {ctx}")
                else:
                    context_parts.append(ctx)
            context = " ".join(context_parts)

            # Get answer
            final_decision = entry.get("final_decision", "")
            if not final_decision and pmid in ground_truth:
                final_decision = ground_truth[pmid]

            if not final_decision:
                continue

            answer_idx = answer_map.get(final_decision.lower(), "")
            if not answer_idx:
                continue

            # Format the question with context
            full_question = f"{question_text}\n\nContext: {context[:1500]}..."  # Truncate long contexts

            sample = DataSample(
                id=f"pubmedqa_{pmid}",
                question=full_question,
                options=options.copy(),
                answer=final_decision.lower(),
                answer_idx=answer_idx,
                metadata={
                    "pmid": pmid,
                    "year": entry.get("YEAR", ""),
                    "meshes": entry.get("MESHES", []),
                    "long_answer": entry.get("LONG_ANSWER", "")
                }
            )
            samples.append(sample)

    if sample_size and sample_size < len(samples):
        random.seed(seed)
        samples = random.sample(samples, sample_size)

    return samples


def load_dataset(
    name: str,
    data_path: str,
    sample_size: Optional[int] = None,
    seed: int = 42
) -> list[DataSample]:
    """Load a dataset by name.

    Args:
        name: Dataset name (medqa, pubmedqa, ddxplus, symcat, medbullets)
        data_path: Path to the data file or directory
        sample_size: Number of samples to load
        seed: Random seed for sampling

    Returns:
        List of DataSample objects
    """
    loaders = {
        "medqa": load_medqa,
        "pubmedqa": load_pubmedqa,
        "ddxplus": load_ddxplus,
        "symcat": load_symcat,
        "medbullets": load_medbullets,
    }

    if name not in loaders:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(loaders.keys())}")
    if name == "pubmedqa":
        return loaders["pubmedqa"](sample_size=sample_size, seed=seed, use_hf=True)
    return loaders[name](data_path, sample_size=sample_size, seed=seed)
