import json
import logging
import sqlite3

from .paths import get_database_path


def column_exists(cursor, table_name, column_name):
    cursor.execute(f"PRAGMA table_info({table_name})")
    columns = [row[1] for row in cursor.fetchall()]
    return column_name in columns


def add_column_if_missing(cursor, table_name, column_definition):
    col_name = column_definition.split()[0]
    if not column_exists(cursor, table_name, col_name):
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_definition}")


def get_connection():
    conn = sqlite3.connect(get_database_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = 1")
    return conn


def create_core_tables(cursor):
    cursor.execute("""CREATE TABLE IF NOT EXISTS Doctors (
        doctor_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS Patients (
        patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_code TEXT UNIQUE,
        name TEXT NOT NULL,
        birth_date DATE,
        sex TEXT
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS BodySites (
        site_id INTEGER PRIMARY KEY AUTOINCREMENT,
        site_name TEXT NOT NULL UNIQUE
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS Records (
        record_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER NOT NULL,
        doctor_id INTEGER NOT NULL,
        site_id INTEGER,
        anatom_site TEXT,
        raw_image_path TEXT NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        note TEXT,
        FOREIGN KEY (patient_id) REFERENCES Patients(patient_id) ON DELETE CASCADE,
        FOREIGN KEY (doctor_id) REFERENCES Doctors(doctor_id),
        FOREIGN KEY (site_id) REFERENCES BodySites(site_id)
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS Images (
        image_id INTEGER PRIMARY KEY AUTOINCREMENT,
        record_id INTEGER NOT NULL,
        image_path TEXT NOT NULL,
        width INTEGER,
        height INTEGER,
        image_type TEXT DEFAULT 'dermoscopy',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (record_id) REFERENCES Records(record_id) ON DELETE CASCADE
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS FeatureGroups (
        feature_group_id INTEGER PRIMARY KEY AUTOINCREMENT,
        group_name TEXT NOT NULL UNIQUE
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS Features (
        feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
        feature_group_id INTEGER NOT NULL,
        code TEXT NOT NULL UNIQUE,
        name_en TEXT NOT NULL,
        description TEXT,
        default_scope TEXT CHECK(default_scope IN ('LESION_LEVEL', 'REGION_BOX', 'BOTH')),
        is_active INTEGER DEFAULT 1,
        FOREIGN KEY (feature_group_id) REFERENCES FeatureGroups(feature_group_id)
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS Lesions (
        lesion_id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id INTEGER,
        record_id INTEGER NOT NULL,
        crop_image_path TEXT,
        ai_box_json TEXT,
        ai_label TEXT,
        ai_confidence REAL,
        is_approved BOOLEAN DEFAULT 0,
        final_box_json TEXT,
        final_label TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (image_id) REFERENCES Images(image_id) ON DELETE SET NULL,
        FOREIGN KEY (record_id) REFERENCES Records(record_id) ON DELETE CASCADE
    )""")


def create_annotation_tables(cursor):
    cursor.execute("""CREATE TABLE IF NOT EXISTS LesionBoxes (
        lesion_box_id INTEGER PRIMARY KEY AUTOINCREMENT,
        lesion_id INTEGER NOT NULL,
        source TEXT NOT NULL CHECK (source IN ('AI', 'USER')),
        x_center REAL NOT NULL,
        y_center REAL NOT NULL,
        width REAL NOT NULL,
        height REAL NOT NULL,
        confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
        is_final INTEGER DEFAULT 0 CHECK (is_final IN (0, 1)),
        created_by_doctor_id INTEGER,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (lesion_id) REFERENCES Lesions(lesion_id) ON DELETE CASCADE,
        FOREIGN KEY (created_by_doctor_id) REFERENCES Doctors(doctor_id)
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS AnnotationSessions (
        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
        record_id INTEGER NOT NULL,
        doctor_id INTEGER NOT NULL,
        started_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        finished_at DATETIME,
        FOREIGN KEY (record_id) REFERENCES Records(record_id) ON DELETE CASCADE,
        FOREIGN KEY (doctor_id) REFERENCES Doctors(doctor_id)
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS FeatureAnnotations (
        annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        lesion_id INTEGER NOT NULL,
        feature_id INTEGER NOT NULL,
        session_id INTEGER,
        source TEXT NOT NULL CHECK (source IN ('USER', 'AI', 'IMPORT')),
        scope TEXT NOT NULL CHECK (scope IN ('LESION_LEVEL', 'REGION_BOX')),
        geometry_type TEXT DEFAULT 'NONE',
        x_center REAL,
        y_center REAL,
        width REAL,
        height REAL,
        x1 REAL,
        y1 REAL,
        x2 REAL,
        y2 REAL,
        measurement_value REAL,
        measurement_unit TEXT,
        selected_value TEXT,
        presence INTEGER DEFAULT 1 CHECK (presence IN (0, 1)),
        severity INTEGER CHECK (severity IS NULL OR severity BETWEEN 0 AND 3),
        confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
        note TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (lesion_id) REFERENCES Lesions(lesion_id) ON DELETE CASCADE,
        FOREIGN KEY (feature_id) REFERENCES Features(feature_id),
        FOREIGN KEY (session_id) REFERENCES AnnotationSessions(session_id)
    )""")


def create_indexes(cursor):
    cursor.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_final_lesion_box ON LesionBoxes(lesion_id) WHERE is_final = 1"
    )
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_patient ON Records(patient_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_doctor ON Records(doctor_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_lesions_record ON Lesions(record_id)")


def run_safe_migrations(cursor):
    add_column_if_missing(cursor, "Features", "is_active INTEGER DEFAULT 1")
    add_column_if_missing(cursor, "FeatureAnnotations", "geometry_type TEXT DEFAULT 'NONE'")
    add_column_if_missing(cursor, "FeatureAnnotations", "x1 REAL")
    add_column_if_missing(cursor, "FeatureAnnotations", "y1 REAL")
    add_column_if_missing(cursor, "FeatureAnnotations", "x2 REAL")
    add_column_if_missing(cursor, "FeatureAnnotations", "y2 REAL")
    add_column_if_missing(cursor, "FeatureAnnotations", "measurement_value REAL")
    add_column_if_missing(cursor, "FeatureAnnotations", "measurement_unit TEXT")
    add_column_if_missing(cursor, "FeatureAnnotations", "selected_value TEXT")


def seed_lookup_data(cursor):
    # DiseaseClasses was intentionally removed in the simplified ERD.
    # Labels are stored directly as text in Lesions.ai_label and Lesions.final_label.
    feature_groups = [
        "Shape",
        "Color",
        "Pigment",
        "Vascular",
        "Keratin/Surface",
        "Regression/White Structures",
        "Texture",
        "Distribution",
    ]
    for grp in feature_groups:
        cursor.execute("INSERT OR IGNORE INTO FeatureGroups (group_name) VALUES (?)", (grp,))

    def seed_feature(grp_name, code, name_en, default_scope):
        cursor.execute(
            "SELECT feature_group_id FROM FeatureGroups WHERE group_name = ?", (grp_name,)
        )
        grp_row = cursor.fetchone()
        if grp_row:
            grp_id = grp_row["feature_group_id"]
            cursor.execute(
                """INSERT OR IGNORE INTO Features (feature_group_id, code, name_en, default_scope)
                              VALUES (?, ?, ?, ?)""",
                (grp_id, code, name_en, default_scope),
            )

    # Shape
    for f in ["asymmetry", "border_irregularity"]:
        seed_feature("Shape", f, f.replace("_", " ").title(), "LESION_LEVEL")
    for f in ["diameter_area"]:
        seed_feature("Shape", f, "Diameter Measurement", "LESION_LEVEL")
    for f in ["circularity_compactness", "eccentricity", "lesion_to_skin_contrast"]:
        seed_feature("Shape", f, f.replace("_", " ").title(), "BOTH")
    # Color
    for f in [
        "black_brown",
        "blue_gray",
        "white",
        "red_pink",
        "purple_blue_red",
        "number_of_colors",
    ]:
        seed_feature("Color", f, f.replace("_", " ").title(), "LESION_LEVEL")
    # Pigment
    for f in [
        "regular_pigment_network",
        "atypical_pigment_network",
        "negative_network",
        "dots",
        "globules",
        "irregular_dots_globules",
        "blotches",
        "irregular_blotches",
        "streaks",
        "radial_streaming",
        "pseudopods",
        "blue_white_veil",
        "homogeneous_pigmentation",
        "cobblestone_pattern",
        "reticular_pattern",
        "globular_pattern",
    ]:
        seed_feature("Pigment", f, f.replace("_", " ").title(), "REGION_BOX")
    # Vascular
    for f in [
        "arborizing_vessels",
        "short_fine_telangiectasia",
        "linear_irregular_vessels",
        "dotted_vessels",
        "glomerular_coiled_vessels",
        "hairpin_vessels",
        "looped_vessels",
        "lacunae_lagoons",
        "red_blue_areas",
        "purple_black_vascular_clods",
        "milky_red_areas",
        "blood_spots_hemorrhage",
    ]:
        seed_feature("Vascular", f, f.replace("_", " ").title(), "REGION_BOX")
    # Keratin/Surface
    for f in [
        "surface_scale",
        "white_yellow_scale",
        "keratin_plug",
        "central_keratin",
        "crust",
        "fissures",
        "ridges",
        "cerebriform_pattern",
        "fingerprint_like_structures",
        "comedo_like_openings",
        "milia_like_cysts",
        "white_circles",
        "rosettes",
    ]:
        seed_feature("Keratin/Surface", f, f.replace("_", " ").title(), "REGION_BOX")
    # Regression/White Structures
    for f in [
        "regression_structures",
        "peppering",
        "scar_like_depigmentation",
        "shiny_white_lines",
    ]:
        seed_feature("Regression/White Structures", f, f.replace("_", " ").title(), "REGION_BOX")


def deactivate_deprecated_features(cursor):
    cursor.execute(
        "UPDATE Features SET is_active = 0 WHERE feature_group_id IN (SELECT feature_group_id FROM FeatureGroups WHERE group_name = 'Color')"
    )
    cursor.execute("UPDATE Features SET is_active = 0 WHERE code IN ('lesion_to_skin_contrast')")


def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    create_core_tables(cursor)
    create_annotation_tables(cursor)
    create_indexes(cursor)
    run_safe_migrations(cursor)
    seed_lookup_data(cursor)
    deactivate_deprecated_features(cursor)
    conn.commit()
    conn.close()


# --- Helper Functions ---
def get_or_create_doctor(name):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT doctor_id FROM Doctors WHERE name = ?", (name,))
    row = cursor.fetchone()
    if row:
        doctor_id = row["doctor_id"]
    else:
        cursor.execute("INSERT INTO Doctors (name) VALUES (?)", (name,))
        doctor_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return doctor_id


def get_or_create_patient(name, birth_date, sex):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT patient_id FROM Patients WHERE name = ? AND birth_date = ? AND sex = ?",
        (name, birth_date, sex),
    )
    row = cursor.fetchone()
    if row:
        patient_id = row["patient_id"]
    else:
        cursor.execute(
            "INSERT INTO Patients (name, birth_date, sex) VALUES (?, ?, ?)", (name, birth_date, sex)
        )
        patient_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return patient_id


def get_or_create_body_site(site_name):
    if not site_name:
        return None
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT site_id FROM BodySites WHERE site_name = ?", (site_name,))
    row = cursor.fetchone()
    if row:
        site_id = row["site_id"]
    else:
        cursor.execute("INSERT INTO BodySites (site_name) VALUES (?)", (site_name,))
        site_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return site_id


def insert_record(doctor_name, patient_name, birth_date, sex, anatom_site, raw_image_path):
    doctor_id = get_or_create_doctor(doctor_name)
    patient_id = get_or_create_patient(patient_name, birth_date, sex)
    site_id = get_or_create_body_site(anatom_site)

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO Records (doctor_id, patient_id, site_id, anatom_site, raw_image_path)
        VALUES (?, ?, ?, ?, ?)
    """,
        (doctor_id, patient_id, site_id, anatom_site, raw_image_path),
    )
    record_id = cursor.lastrowid

    # Try to get image dimensions
    width, height = None, None
    try:
        import cv2

        img = cv2.imread(raw_image_path)
        if img is not None:
            height, width, _ = img.shape
    except Exception:
        logging.warning(
            "Could not read image dimensions for %s",
            raw_image_path,
            exc_info=True,
        )

    cursor.execute(
        """
        INSERT OR IGNORE INTO Images (record_id, image_path, width, height)
        VALUES (?, ?, ?, ?)
    """,
        (record_id, raw_image_path, width, height),
    )
    conn.commit()
    conn.close()
    logging.info(f"Inserted new Record ID: {record_id} for Patient ID: {patient_id}")
    return record_id


def insert_approved_lesion(
    record_id,
    crop_image_path,
    ai_box,
    ai_label,
    ai_confidence,
    final_box,
    final_label,
    doctor_id=None,
):
    # Backward compatible implementation but also uses new schema
    conn = get_connection()
    cursor = conn.cursor()

    ai_box_json = json.dumps(ai_box) if ai_box else None
    final_box_json = json.dumps(final_box) if final_box else None

    cursor.execute(
        """
        INSERT INTO Lesions (record_id, crop_image_path, ai_box_json, ai_label, ai_confidence, is_approved, final_box_json, final_label)
        VALUES (?, ?, ?, ?, ?, 1, ?, ?)
    """,
        (
            record_id,
            crop_image_path,
            ai_box_json,
            ai_label,
            ai_confidence,
            final_box_json,
            final_label,
        ),
    )
    lesion_id = cursor.lastrowid

    if final_box:
        x, y, w, h = final_box
        cursor.execute(
            """
            INSERT INTO LesionBoxes (lesion_id, source, x_center, y_center, width, height, is_final, created_by_doctor_id)
            VALUES (?, 'USER', ?, ?, ?, ?, 1, ?)
        """,
            (lesion_id, x, y, w, h, doctor_id),
        )

    conn.commit()
    conn.close()
    logging.info(f"Successfully saved approved lesion ID: {lesion_id} for record ID: {record_id}")
    return lesion_id


def get_lesions_by_record(record_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM Lesions WHERE record_id = ?", (record_id,))
    rows = cursor.fetchall()
    conn.close()

    results = []
    for row in rows:
        r_dict = dict(row)
        r_dict["ai_box"] = json.loads(r_dict["ai_box_json"]) if r_dict["ai_box_json"] else None
        r_dict["final_box"] = (
            json.loads(r_dict["final_box_json"]) if r_dict["final_box_json"] else None
        )
        results.append(r_dict)
    return results


def get_all_approved_lesions(start_date=None, end_date=None):
    conn = get_connection()
    cursor = conn.cursor()
    query = """
        SELECT
            L.lesion_id, L.record_id, L.final_label, L.crop_image_path, L.final_box_json,
            R.raw_image_path, R.anatom_site, R.created_at,
            P.patient_id, P.patient_code, P.birth_date, P.sex
        FROM Lesions L
        JOIN Records R ON L.record_id = R.record_id
        JOIN Patients P ON R.patient_id = P.patient_id
        WHERE L.is_approved = 1
    """
    params = []
    if start_date:
        query += " AND date(R.created_at) >= date(?)"
        params.append(start_date)
    if end_date:
        query += " AND date(R.created_at) <= date(?)"
        params.append(end_date)

    cursor.execute(query, params)
    rows = cursor.fetchall()

    results = []
    for row in rows:
        d = dict(row)
        if d["final_box_json"]:
            d["box"] = json.loads(d["final_box_json"])
        else:
            # Fallback to look at LesionBoxes if json is empty
            cursor.execute(
                "SELECT x_center, y_center, width, height FROM LesionBoxes WHERE lesion_id = ? AND is_final = 1",
                (d["lesion_id"],),
            )
            box_row = cursor.fetchone()
            if box_row:
                d["box"] = [
                    box_row["x_center"],
                    box_row["y_center"],
                    box_row["width"],
                    box_row["height"],
                ]
            else:
                d["box"] = None
        d["label"] = d["final_label"]  # For backward compatibility with report generator
        results.append(d)
    conn.close()
    return results


def get_features_grouped():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT G.group_name, F.feature_id, F.code, F.name_en, F.default_scope
        FROM FeatureGroups G
        JOIN Features F ON G.feature_group_id = F.feature_group_id
        WHERE F.is_active = 1
        ORDER BY G.feature_group_id, F.feature_id
    """)
    rows = cursor.fetchall()
    conn.close()

    grouped = {}
    for r in rows:
        grp = r["group_name"]
        if grp not in grouped:
            grouped[grp] = []
        grouped[grp].append(dict(r))
    return grouped


def insert_boolean_feature_annotation(lesion_id, feature_id, presence, note=None):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO FeatureAnnotations (lesion_id, feature_id, source, scope, geometry_type, presence, note)
        VALUES (?, ?, 'USER', 'LESION_LEVEL', 'BOOLEAN', ?, ?)
    """,
        (lesion_id, feature_id, presence, note),
    )
    annotation_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logging.info(
        f"Successfully saved feature annotation (ID: {annotation_id}) for lesion ID: {lesion_id}"
    )
    return annotation_id


def insert_line_measurement_annotation(lesion_id, feature_id, x1, y1, x2, y2, value_mm, note=None):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO FeatureAnnotations (lesion_id, feature_id, source, scope, geometry_type, x1, y1, x2, y2, measurement_value, measurement_unit, note)
        VALUES (?, ?, 'USER', 'LESION_LEVEL', 'LINE', ?, ?, ?, ?, ?, 'mm', ?)
    """,
        (lesion_id, feature_id, x1, y1, x2, y2, value_mm, note),
    )
    annotation_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logging.info(
        f"Successfully saved feature annotation (ID: {annotation_id}) for lesion ID: {lesion_id}"
    )
    return annotation_id


def insert_choice_feature_annotation(lesion_id, feature_id, selected_value, note=None):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO FeatureAnnotations (lesion_id, feature_id, source, scope, geometry_type, selected_value, note)
        VALUES (?, ?, 'USER', 'LESION_LEVEL', 'CHOICE', ?, ?)
    """,
        (lesion_id, feature_id, selected_value, note),
    )
    annotation_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logging.info(
        f"Successfully saved feature annotation (ID: {annotation_id}) for lesion ID: {lesion_id}"
    )
    return annotation_id


def insert_box_feature_annotation(lesion_id, feature_id, box, note=None):
    conn = get_connection()
    cursor = conn.cursor()
    if box:
        x, y, w, h = box
    else:
        x, y, w, h = None, None, None, None

    cursor.execute(
        """
        INSERT INTO FeatureAnnotations (lesion_id, feature_id, source, scope, geometry_type, x_center, y_center, width, height, note)
        VALUES (?, ?, 'USER', 'REGION_BOX', 'BOX', ?, ?, ?, ?, ?)
    """,
        (lesion_id, feature_id, x, y, w, h, note),
    )
    annotation_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logging.info(
        f"Successfully saved feature annotation (ID: {annotation_id}) for lesion ID: {lesion_id}"
    )
    return annotation_id


def insert_feature_annotation(
    lesion_id,
    feature_id,
    source,
    scope,
    box=None,
    session_id=None,
    confidence=None,
    severity=None,
    note=None,
):
    conn = get_connection()
    cursor = conn.cursor()
    if box and scope == "REGION_BOX":
        x, y, w, h = box
    else:
        x, y, w, h = None, None, None, None

    cursor.execute(
        """
        INSERT INTO FeatureAnnotations (lesion_id, feature_id, session_id, source, scope, x_center, y_center, width, height, severity, confidence, note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (lesion_id, feature_id, session_id, source, scope, x, y, w, h, severity, confidence, note),
    )
    annotation_id = cursor.lastrowid
    conn.commit()
    conn.close()
    logging.info(
        f"Successfully saved feature annotation (ID: {annotation_id}) for lesion ID: {lesion_id}"
    )
    return annotation_id


def delete_feature_annotation(annotation_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM FeatureAnnotations WHERE annotation_id = ?", (annotation_id,))
    conn.commit()
    conn.close()


def get_feature_annotations_by_lesion(lesion_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT A.annotation_id, A.lesion_id, A.feature_id, A.scope, A.geometry_type, A.x_center, A.y_center, A.width, A.height, A.x1, A.y1, A.x2, A.y2, A.measurement_value, A.measurement_unit, A.selected_value, A.presence, A.severity, A.note, A.source,
               F.name_en, F.code, G.group_name
        FROM FeatureAnnotations A
        JOIN Features F ON A.feature_id = F.feature_id
        JOIN FeatureGroups G ON F.feature_group_id = G.feature_group_id
        WHERE A.lesion_id = ?
    """,
        (lesion_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_feature_annotations(start_date=None, end_date=None):
    conn = get_connection()
    cursor = conn.cursor()
    query = """
        SELECT
            A.annotation_id, A.lesion_id, L.record_id, P.patient_id, P.patient_code,
            G.group_name as feature_group, F.code as feature_code, F.name_en as feature_name,
            A.scope, A.geometry_type, A.x_center, A.y_center, A.width, A.height, A.x1, A.y1, A.x2, A.y2, A.measurement_value, A.measurement_unit, A.selected_value, A.presence, A.severity, A.source, A.note, A.created_at
        FROM FeatureAnnotations A
        JOIN Features F ON A.feature_id = F.feature_id
        JOIN FeatureGroups G ON F.feature_group_id = G.feature_group_id
        JOIN Lesions L ON A.lesion_id = L.lesion_id
        JOIN Records R ON L.record_id = R.record_id
        JOIN Patients P ON R.patient_id = P.patient_id
        WHERE 1=1
    """
    params = []
    if start_date:
        query += " AND date(A.created_at) >= date(?)"
        params.append(start_date)
    if end_date:
        query += " AND date(A.created_at) <= date(?)"
        params.append(end_date)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]
