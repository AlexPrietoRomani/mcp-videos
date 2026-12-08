#!/usr/bin/env python3
"""Herramienta del tablero de project-suite: resuelve las rutas del track activo,
mantiene el indice de un tablero partido en un archivo por Fase, calcula roll-up
automatico de checkboxes, y lleva/trae esos documentos --que estan gitignorados--
entre el repo principal y una worktree con alcance por Fase o Subfase.

Run: python scripts/tablero.py --indice | --verificar | --rollup | --partir | --worktree FNN[/SFx.y] | --sync | --validar-deps | --next | --complejidad | --nota T-ID "msg"
Stdlib only.
"""
import argparse
from datetime import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from scripts.locks import FileLock, atomic_write_text  # type: ignore[import-not-found]
except ImportError:
    try:
        from locks import FileLock, atomic_write_text  # type: ignore[no-redef]
    except ImportError:
        from contextlib import nullcontext

        def FileLock(root, name, timeout_s=60.0, poll_s=0.1, owner="", cmd=""):  # type: ignore[misc]
            return nullcontext()

        def atomic_write_text(path, text, encoding="utf-8", expected_sha256=None, retries=5, retry_delay_s=0.05):  # type: ignore[misc]
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding=encoding)
            return target

ARCHIVO_TRACK = Path(".project-suite") / "track"
ORIGEN = ".project-suite-origen.json"

#: Los marcadores llevan `-tareas` a proposito y NO son genericos: un tablero habla de
#: sus propias herramientas, asi que su marcador tiene que ser distinto de cualquier
#: cadena citable adentro. Se buscan anclados a inicio de linea, segundo candado.
MARCA_INICIO = "<!-- indice-tareas:inicio -->"
MARCA_FIN = "<!-- indice-tareas:fin -->"

#: Marcadores internos para el indice de Subfases y Tareas dentro del archivo de cada Fase.
MARCA_FASE_INICIO = "<!-- indice-fase:inicio -->"
MARCA_FASE_FIN = "<!-- indice-fase:fin -->"

#: El calificador entre el numero y el guion no es opcional: `F21` y `F21 (reapertura)`
#: pueden convivir, y sin capturarlo la segunda Fase no casa y su contenido desaparece
#: del corte sin que nada falle.
PATRON_FASE = re.compile(r"^## \[([ X/!-])\] (?:Fase |F)(\d+)([^—]*)— (.+)$")
PATRON_SUBFASE = re.compile(r"^### \[([ X/!-])\] (SF\d+\.\d+) — (.+)$")
PATRON_TAREA = re.compile(r"^(####|\s*-\s*) \[([ X/!-])\] (T\d+\.\d+\.\d+) — (.+)$")
PATRON_ACCION = re.compile(r"^\s+-\s+\[([ X/!-])\] (?:A\d+\.\d+\.\d+\.\d+|Paso|\d+).*$")
PATRON_DEPENDE_DE = re.compile(r"^\s*-\s*\*\*Depende de:\*\*\s*(.*)$", re.IGNORECASE)
PATRON_NOTAS_EJECUCION = re.compile(r"^\s*-\s*\*\*Notas de ejecución:\*\*\s*$", re.IGNORECASE)
PATRON_ARCHIVO_REF = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?:[A-Za-z0-9_.\-]+/)*[A-Za-z0-9_\-]+\.([A-Za-z][A-Za-z0-9]{0,7})(?![A-Za-z0-9_./])"
)

EXTENSIONES_ARCHIVO_COMUNES = {
    "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "rs", "go", "java", "kt",
    "rb", "php", "r", "sql", "md", "json", "jsonl", "yaml", "yml", "toml",
    "ini", "cfg", "html", "css", "scss", "astro", "sh", "bash", "ps1", "bat",
    "txt", "csv", "xml", "svg", "env", "lock",
}

ESTADOS_SATISFECHOS = {"X", "-"}
ESTADOS_PENDIENTES = {" ", "/"}

VACIAS = {"el", "la", "lo", "los", "las", "un", "una", "unos", "unas", "de", "del",
          "y", "o", "a", "en", "con", "por", "para", "que", "se", "su", "sus", "al",
          "es", "the", "of", "and", "to", "in", "for"}


# --- Track y rutas ---------------------------------------------------------------

def raiz_repo(inicio: Path | None = None) -> Path:
    """Sube desde `inicio` hasta el directorio que contiene .git."""
    d = (inicio or Path.cwd()).resolve()
    for cand in [d, *d.parents]:
        if (cand / ".git").exists():
            return cand
    return d


def tracks(raiz: Path) -> list:
    """Los tracks del repo: directorios bajo docs/plan/ que contienen plan_maestro.md.

    Vacio en layout plano (docs/plan/plan_maestro.md), que es el caso de un solo plan.
    """
    base = raiz / "docs" / "plan"
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if (d / "plan_maestro.md").is_file())


def resolver_track(raiz: Path, pedido: str | None = None) -> str:
    """El track a usar, o None si el repo tiene layout plano.

    Orden: --track explicito > docs/plan/plan_maestro.md (plano) > .project-suite/track
    > el unico disponible. Con varios y sin activo valido, sale pidiendo /track.
    """
    disponibles = tracks(raiz)
    if pedido:
        if pedido not in disponibles:
            raise SystemExit(
                f"track '{pedido}' no existe. Disponibles: {', '.join(disponibles) or 'ninguno'}")
        return pedido
    if (raiz / "docs" / "plan" / "plan_maestro.md").is_file():
        return None
    if not disponibles:
        raise SystemExit(
            "no hay plan: falta docs/plan/plan_maestro.md o docs/plan/<track>/plan_maestro.md")
    try:
        activo = (raiz / ARCHIVO_TRACK).read_text(encoding="utf-8").strip()
    except OSError:
        activo = ""
    if activo in disponibles:
        return activo
    if len(disponibles) == 1:
        return disponibles[0]
    raise SystemExit(
        f"varios tracks y ninguno activo: {', '.join(disponibles)}. Elegi uno con /track <slug>")


def rutas(raiz: Path, track: str) -> dict:
    """Las tres rutas del track: plan maestro, tablero y carpeta de Fases."""
    sub = Path(track) if track else Path()
    return {
        "raiz": raiz,
        "track": track,
        "plan": raiz / "docs" / "plan" / sub / "plan_maestro.md",
        "tablero": raiz / "docs" / "task" / sub / "tareas.md",
        "fases": raiz / "docs" / "task" / sub / "fases",
    }


# --- Anclas, nombres de archivo, rollup e indice ---------------------------------

def ancla_de_titulo(titulo: str) -> str:
    """El fragmento `#...` que GitHub genera para un encabezado.

    Minusculas, se cae todo lo que no sea alfanumerico, espacio, guion o guion bajo
    (los acentos SI sobreviven, como en GitHub), y los espacios pasan a guiones.
    """
    t = "".join(c for c in titulo.strip().lower() if c.isalnum() or c in " -_")
    return t.replace(" ", "-")


def nombre_de_archivo(numero: str, calificador: str, titulo: str) -> str:
    """El `FNN-slug.md` estable de una Fase."""
    slug = ancla_de_titulo(f"{calificador.strip()} {titulo}".strip())
    slug = slug.translate(str.maketrans("áéíóúüñ", "aeiouun")).strip("-")
    palabras = [p for p in slug.split("-") if p and p not in VACIAS][:4]
    return f"F{int(numero):02d}-{'-'.join(palabras)}.md"


def calc_rollup_estado(items: list) -> str:
    """Calcula el estado roll-up ('X', '/', ' ', '!', '-') para una lista de items."""
    if not items:
        return None
    estados = [it["estado"] for it in items]
    if all(e == "-" for e in estados):
        return "-"
    if any(e == "!" for e in estados):
        return "!"
    if all(e in ("X", "-") for e in estados):
        return "X"
    if any(e in ("X", "/") for e in estados):
        return "/"
    return " "


def parse_and_rollup_texto(contenido: str) -> str:
    """Aplica roll-up de checkboxes e inyecta/actualiza el indice interno de la Fase."""
    # Retirar temporalmente el bloque de indice interno para no alterar el parseo
    ini = re.search(rf"^{re.escape(MARCA_FASE_INICIO)}$", contenido, re.M)
    fin = re.search(rf"^{re.escape(MARCA_FASE_FIN)}$", contenido, re.M)
    if ini and fin and ini.start() < fin.end():
        limpio = contenido[:ini.start()].rstrip() + "\n\n" + contenido[fin.end():].lstrip()
    else:
        limpio = contenido

    lineas = limpio.splitlines()
    fase_idx = None
    fase_info = None
    subfases = []

    current_sf = None
    current_tarea = None

    for i, line in enumerate(lineas):
        mf = PATRON_FASE.match(line)
        if mf and fase_idx is None:
            fase_idx = i
            fase_info = {
                "estado": mf.group(1),
                "num": mf.group(2),
                "calif": mf.group(3),
                "tit": mf.group(4),
            }
            continue
        ms = PATRON_SUBFASE.match(line)
        if ms:
            current_sf = {
                "idx": i,
                "id": ms.group(2),
                "tit": ms.group(3),
                "estado": ms.group(1),
                "tareas": [],
            }
            subfases.append(current_sf)
            current_tarea = None
            continue
        mt = PATRON_TAREA.match(line)
        if mt and current_sf is not None:
            current_tarea = {
                "idx": i,
                "prefix": mt.group(1),
                "id": mt.group(3),
                "tit": mt.group(4),
                "estado": mt.group(2),
                "acciones": [],
            }
            current_sf["tareas"].append(current_tarea)
            continue
        ma = PATRON_ACCION.match(line)
        if ma and current_tarea is not None:
            current_tarea["acciones"].append({"idx": i, "estado": ma.group(1)})
            continue

    # Roll-up: acciones -> tareas -> subfases -> fase
    for sf in subfases:
        for t in sf["tareas"]:
            est_acc = calc_rollup_estado(t["acciones"])
            if est_acc is not None:
                t["estado"] = est_acc
        est_tar = calc_rollup_estado(sf["tareas"])
        if est_tar is not None:
            sf["estado"] = est_tar

    if fase_info:
        est_sf = calc_rollup_estado(subfases)
        if est_sf is not None:
            fase_info["estado"] = est_sf

    # Reconstruir lineas
    if fase_idx is not None and fase_info:
        tit_fase = fase_info["tit"]
        lineas[fase_idx] = (
            f"## [{fase_info['estado']}] Fase {fase_info['num']}{fase_info['calif']}— {tit_fase}"
        )

    for sf in subfases:
        lineas[sf["idx"]] = f"### [{sf['estado']}] {sf['id']} — {sf['tit']}"
        for t in sf["tareas"]:
            lineas[t["idx"]] = f"{t['prefix']} [{t['estado']}] {t['id']} — {t['tit']}"

    # Generar bloque de indice de la Fase
    bloque_lineas = [MARCA_FASE_INICIO, "", "> **Índice de la Fase:**"]
    for sf in subfases:
        bloque_lineas.append(f"- [{sf['estado']}] {sf['id']} — {sf['tit']}")
        for t in sf["tareas"]:
            bloque_lineas.append(f"  - [{t['estado']}] {t['id']} — {t['tit']}")
    bloque_lineas += ["", MARCA_FASE_FIN]
    bloque_str = "\n".join(bloque_lineas)

    # Inyectar inmediatamente después del encabezado de la Fase
    if fase_idx is not None:
        cuerpo = (
            "\n".join(lineas[:fase_idx + 1])
            + "\n\n"
            + bloque_str
            + "\n\n"
            + "\n".join(lineas[fase_idx + 1:]).lstrip("\n")
        )
    else:
        cuerpo = bloque_str + "\n\n" + "\n".join(lineas)
    return cuerpo.rstrip() + "\n"


def _actualizar_rollup_unlocked(fase_path: Path) -> bool:
    """Aplica roll-up al archivo de fase sin adquirir lock (uso interno bajo FileLock)."""
    if not fase_path.is_file():
        return False
    expected_hash = sha256(fase_path)
    texto_original = fase_path.read_text(encoding="utf-8")
    texto_nuevo = parse_and_rollup_texto(texto_original)
    if texto_nuevo != texto_original:
        atomic_write_text(fase_path, texto_nuevo, encoding="utf-8", expected_sha256=expected_hash)
        return True
    return False


def actualizar_rollup(fase_path: Path) -> bool:
    """Aplica roll-up al archivo de fase en disco si cambio algo. Devuelve True si cambio."""
    if not fase_path.is_file():
        return False
    raiz = raiz_repo(fase_path.parent)
    with FileLock(raiz, "board", timeout_s=15.0, owner="tablero", cmd="actualizar_rollup"):
        return _actualizar_rollup_unlocked(fase_path)


def entradas_de_las_fases(carpeta: Path) -> list:
    """Lee `fases/` y devuelve [(archivo, estado, etiqueta_fase, [(estado, etiqueta_sf)])]."""
    salida = []
    if not carpeta.is_dir():
        return salida
    for archivo in sorted(carpeta.glob("F*.md")):
        estado_fase = etiqueta_fase = None
        subfases = []
        en_indice_fase = False
        for linea in archivo.read_text(encoding="utf-8").splitlines():
            if linea.strip() == MARCA_FASE_INICIO:
                en_indice_fase = True
                continue
            if linea.strip() == MARCA_FASE_FIN:
                en_indice_fase = False
                continue
            if en_indice_fase:
                continue

            mf = PATRON_FASE.match(linea)
            if mf and etiqueta_fase is None:
                estado_fase = mf.group(1)
                etiqueta_fase = f"F{int(mf.group(2))}{mf.group(3).rstrip()} — {mf.group(4)}"
                continue
            ms = PATRON_SUBFASE.match(linea)
            if ms:
                subfases.append((ms.group(1), f"{ms.group(2)} — {ms.group(3)}"))
        if etiqueta_fase:
            salida.append((archivo.name, estado_fase, etiqueta_fase, subfases))
    return salida


def bloque_markdown(entradas: list) -> str:
    """El indice del tablero general (tareas.md):

    La Fase enlaza a su archivo; las Sub fases se listan sin enlaces (solo estado y titulo).
    """
    lineas = [MARCA_INICIO, "",
              "> Una Fase por archivo, bajo [`fases/`](fases/). Regenerar con",
              "> `python scripts/tablero.py --indice`; `--verificar` avisa si quedo viejo.", ""]
    for archivo, estado, etiqueta, subfases in entradas:
        lineas.append(f"- [{estado}] [**{etiqueta}**](fases/{archivo})")
        for est_sf, etq_sf in subfases:
            lineas.append(f"  - [{est_sf}] {etq_sf}")
    lineas += ["", MARCA_FIN]
    return "\n".join(lineas)


def _reemplazar_bloque(texto: str, bloque: str) -> str:
    """Sustituye el contenido entre marcadores, buscandolos anclados a inicio de linea."""
    ini = re.search(rf"^{re.escape(MARCA_INICIO)}$", texto, re.M)
    fin = re.search(rf"^{re.escape(MARCA_FIN)}$", texto, re.M)
    if not ini or not fin or fin.start() < ini.start():
        raise SystemExit(
            f"el tablero no tiene los marcadores {MARCA_INICIO} / {MARCA_FIN}: "
            "agregalos donde va el indice (ver templates/plantilla_tareas.md)")
    return texto[:ini.start()] + bloque + texto[fin.end():]


def escribir_indice(r: dict) -> bool:
    """Regenera roll-ups de las Fases y el bloque del indice en tareas.md. True si cambio algo."""
    with FileLock(r["raiz"], "board", timeout_s=15.0, owner="tablero", cmd="escribir_indice"):
        cambios_fases = False
        if r["fases"].is_dir():
            for f in sorted(r["fases"].glob("F*.md")):
                if _actualizar_rollup_unlocked(f):
                    cambios_fases = True

        expected_hash = sha256(r["tablero"])
        actual = r["tablero"].read_text(encoding="utf-8")
        nuevo = _reemplazar_bloque(actual, bloque_markdown(entradas_de_las_fases(r["fases"])))
        if nuevo == actual:
            return cambios_fases
        atomic_write_text(r["tablero"], nuevo, encoding="utf-8", expected_sha256=expected_hash)
        return True


def verificar_indice(r: dict) -> bool:
    """True si el indice y los roll-ups estan al dia. No escribe."""
    if r["fases"].is_dir():
        for f in sorted(r["fases"].glob("F*.md")):
            orig = f.read_text(encoding="utf-8")
            if parse_and_rollup_texto(orig) != orig:
                return False
    actual = r["tablero"].read_text(encoding="utf-8")
    return _reemplazar_bloque(actual, bloque_markdown(entradas_de_las_fases(r["fases"]))) == actual


# --- Migracion de un tablero monolitico -------------------------------------------

def partir(r: dict) -> list:
    """Corta un tablero monolitico en un archivo por Fase y deja el tablero como portada.

    Escribe `tareas.md.bak` al lado antes de tocar nada.
    """
    texto = r["tablero"].read_text(encoding="utf-8")
    lineas = texto.splitlines(keepends=True)
    cortes = [
        (i, PATRON_FASE.match(linea))
        for i, linea in enumerate(lineas)
        if PATRON_FASE.match(linea)
    ]
    if not cortes:
        raise SystemExit("no se encontro ninguna Fase (`## [ ] Fase N — ...`) en el tablero")

    r["tablero"].with_suffix(".md.bak").write_text(texto, encoding="utf-8")
    r["fases"].mkdir(parents=True, exist_ok=True)

    creados = []
    for orden, (inicio, m) in enumerate(cortes):
        fin = cortes[orden + 1][0] if orden + 1 < len(cortes) else len(lineas)
        destino = r["fases"] / nombre_de_archivo(m.group(2), m.group(3), m.group(4))
        if destino.exists():
            raise SystemExit(f"colision de nombres: {destino.name} ya existe")
        destino.write_text("".join(lineas[inicio:fin]).rstrip() + "\n", encoding="utf-8")
        actualizar_rollup(destino)
        creados.append(destino)

    portada = "".join(lineas[:cortes[0][0]]).rstrip() + "\n"
    r["tablero"].write_text(portada, encoding="utf-8")
    escribir_indice(r)
    return creados


# --- Worktree: llevar y traer los documentos ignorados ------------------------------

def sha256(p: Path) -> str:
    """Hash del contenido, o '' si el archivo no existe."""
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def resolver_objetivo(r: dict, pedido: str) -> tuple:
    """Resuelve pedido de Fase o Subfase (ej. 'F02', 'F2', 'SF2.1', 'sf2.1', 'F02/SF2.1').

    Devuelve (prefijo_fase, subfase_id_o_none, Path_archivo_fase).
    """
    p = pedido.strip()
    subfase = None
    msf = re.search(r"SF(\d+)\.(\d+)", p, re.IGNORECASE)
    if msf:
        f_num = int(msf.group(1))
        prefijo = f"F{f_num:02d}"
        subfase = f"SF{msf.group(1)}.{msf.group(2)}"
    else:
        m_num = re.search(r"\d+", p)
        if not m_num:
            raise SystemExit(
                f"identificador no reconocido: '{pedido}'. Usa FNN (ej. F02) o SFx.y (ej. SF2.1)"
            )
        prefijo = f"F{int(m_num.group(0)):02d}"

    archivos = sorted(r["fases"].glob(f"{prefijo}*.md"))
    if not archivos:
        raise SystemExit(f"no hay ninguna Fase {prefijo} en {r['fases']}")
    archivo = archivos[0]

    if subfase:
        contenido = archivo.read_text(encoding="utf-8")
        if subfase not in contenido:
            raise SystemExit(f"la subfase {subfase} no existe en {archivo.name}")

    return prefijo, subfase, archivo


def archivos_de_la_fase(r: dict, pedido: str) -> list:
    """Plan maestro, tablero y SOLO el archivo de esa Fase, relativos a la raiz."""
    _prefijo, _, archivo = resolver_objetivo(r, pedido)
    seleccion = [r["plan"], r["tablero"], archivo]
    return [p.relative_to(r["raiz"]) for p in seleccion if p.exists()]


def copiar_a_worktree(r: dict, worktree: Path, pedido: str) -> list:
    """Copia los documentos ignorados que la Fase/Subfase necesita y deja el registro de origen.

    git no los lleva --estan gitignorados a proposito--, asi que la copia es la unica via.
    """
    prefijo, subfase, archivo = resolver_objetivo(r, pedido)
    relativos = archivos_de_la_fase(r, pedido)
    for rel in relativos:
        destino = worktree / rel
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["raiz"] / rel, destino)

    (worktree / ORIGEN).write_text(json.dumps({
        "track": r["track"],
        "raiz": str(r["raiz"]),
        "scope": {
            "fase": prefijo,
            "subfase": subfase,
            "archivo": archivo.name,
        },
        "archivos": {rel.as_posix(): sha256(r["raiz"] / rel) for rel in relativos},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return relativos


def sincronizar(worktree: Path, raiz: Path | None = None) -> tuple:
    """Copia worktree -> repo principal verificando scope. Devuelve (aplicados, divergentes).

    Ante divergencia NO escribe. Bloquea si la worktree intento tocar archivos fuera de su scope.
    """
    registro_path = worktree / ORIGEN
    if not registro_path.exists():
        raise SystemExit(f"{worktree} no tiene {ORIGEN}: no fue creada con --worktree")
    registro = json.loads(registro_path.read_text(encoding="utf-8"))
    raiz = Path(raiz or registro["raiz"])

    # Validacion estricta de alcance (Scope bounding)
    scope = registro.get("scope", {})
    fase_permitida = scope.get("fase")
    if fase_permitida:
        # Verificar si hay archivos de fases tocados fuera de scope
        fases_dir = worktree / "docs" / "task"
        if registro.get("track"):
            fases_dir = fases_dir / registro["track"]
        fases_dir = fases_dir / "fases"
        if fases_dir.is_dir():
            for f in fases_dir.glob("F*.md"):
                if not f.name.startswith(fase_permitida):
                    scope_desc = scope.get("subfase") or "fase completa"
                    raise SystemExit(
                        f"CAMBIO BLOQUEADO: esta worktree esta acotada a {fase_permitida} "
                        f"({scope_desc}). No tiene permisos para modificar '{f.name}'. "
                        "Los cambios fuera de esta Fase solo se permiten desde master/main."
                    )

    with FileLock(raiz, "board", timeout_s=15.0, owner="tablero", cmd="sincronizar"):
        aplicados, divergentes = [], []
        for rel, hash_origen in registro["archivos"].items():
            origen, destino = worktree / rel, raiz / rel
            if not origen.exists():
                continue
            hash_actual = sha256(destino)
            if hash_actual != hash_origen and hash_actual != sha256(origen):
                divergentes.append(rel)
                continue
            destino.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                destino,
                origen.read_text(encoding="utf-8"),
                encoding="utf-8",
                expected_sha256=hash_actual,
            )
            if destino.name.endswith(".md") and "fases" in destino.parts:
                _actualizar_rollup_unlocked(destino)
            registro["archivos"][rel] = sha256(destino)
            aplicados.append(rel)

        atomic_write_text(
            registro_path,
            json.dumps(registro, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return aplicados, divergentes


def crear_worktree(r: dict, pedido: str) -> Path:
    """Crea rama y worktree para la Fase o Subfase, y copia adentro los documentos del plan."""
    _prefijo, subfase, archivo = resolver_objetivo(r, pedido)
    nombre = f"{archivo.stem}-{subfase.lower().replace('.', '-')}" if subfase else archivo.stem

    destino = r["raiz"] / ".claude" / "worktrees" / nombre

    ignorado = subprocess.run(["git", "check-ignore", "-q", ".claude/worktrees/"],
                              cwd=r["raiz"]).returncode == 0
    if not ignorado:
        print("AVISO: .claude/worktrees/ no esta en .gitignore. Son repos embebidos y "
              "nunca deben llegar al indice -- agregalo antes de commitear.")

    subprocess.run(["git", "worktree", "add", "-b", f"fase/{nombre}", str(destino), "HEAD"],
                   cwd=r["raiz"], check=True)
    copiar_a_worktree(r, destino, pedido)
    return destino


# --- Dependencias, Inteligencia y Notas de ejecucion -------------------------------

def _parsear_lista_dependencias(valor_crudo: str) -> list:
    """Extrae los IDs de dependencias separados por coma desde una linea Depende de."""
    limpio = valor_crudo.strip()
    if not limpio or limpio.lower() in {"-", "—", "ninguno", "ninguna", "n/a", "none", "sin dependencias"}:
        return []
    resultado = []
    for token in limpio.split(","):
        dep_id = token.strip().strip("`").strip()
        if dep_id and dep_id not in resultado:
            resultado.append(dep_id)
    return resultado


def _extraer_archivos_referenciados(texto: str) -> list:
    """Detecta rutas o nombres de archivo unicos mencionados en el cuerpo de una Tarea."""
    sin_urls = re.sub(r"https?://\S+", " ", texto)
    encontrados = set()
    for match in PATRON_ARCHIVO_REF.finditer(sin_urls):
        candidato = match.group(0).lstrip("./")
        extension = match.group(1).lower()
        if "/" in candidato or extension in EXTENSIONES_ARCHIVO_COMUNES:
            encontrados.add(candidato)
    return sorted(encontrados)


def _normalizar_numero_fase(fase_filtro: str) -> int:
    """Convierte 'F12', 'F01' o '12' en el numero entero de Fase."""
    match = re.search(r"\d+", fase_filtro.strip())
    if not match:
        raise SystemExit(f"identificador de Fase no valido: '{fase_filtro}'. Usa FNN (ej. F12).")
    return int(match.group(0))


def cargar_grafo_tablero(r: dict) -> dict:
    """Parsea todas las Fases de `fases/` en estructuras de Fases, Subfases, Tareas y dependencias."""
    fases = {}
    subfases = {}
    tareas = {}
    tareas_lista = []

    if not r["fases"].is_dir():
        return {"fases": fases, "subfases": subfases, "tareas": tareas, "tareas_lista": tareas_lista, "nodes": {}}

    for archivo in sorted(r["fases"].glob("F*.md")):
        lineas = archivo.read_text(encoding="utf-8").splitlines()
        en_indice_fase = False
        en_bloque_codigo = False
        fase_actual = None
        sf_actual = None
        tarea_actual = None

        for linea in lineas:
            stripped = linea.strip()
            if stripped == MARCA_FASE_INICIO:
                en_indice_fase = True
                continue
            if stripped == MARCA_FASE_FIN:
                en_indice_fase = False
                continue
            if en_indice_fase:
                continue

            if stripped.startswith("```"):
                en_bloque_codigo = not en_bloque_codigo
                if tarea_actual is not None:
                    tarea_actual["body_lines"].append(linea)
                continue

            if not en_bloque_codigo:
                mf = PATRON_FASE.match(linea)
                if mf and fase_actual is None:
                    num = int(mf.group(2))
                    fase_actual = {
                        "num": num,
                        "id": f"F{num}",
                        "tag": f"F{num:02d}",
                        "estado": mf.group(1),
                        "titulo": mf.group(4),
                        "archivo": archivo.name,
                    }
                    fases[fase_actual["id"]] = fase_actual
                    sf_actual = None
                    tarea_actual = None
                    continue

                ms = PATRON_SUBFASE.match(linea)
                if ms:
                    sf_id = ms.group(2)
                    sf_actual = {
                        "id": sf_id,
                        "estado": ms.group(1),
                        "titulo": ms.group(3),
                        "fase_num": fase_actual["num"] if fase_actual else None,
                        "fase_id": fase_actual["id"] if fase_actual else None,
                        "fase_tag": fase_actual["tag"] if fase_actual else None,
                        "archivo": archivo.name,
                        "deps": [],
                        "tareas": [],
                    }
                    subfases[sf_id] = sf_actual
                    tarea_actual = None
                    continue

                mt = PATRON_TAREA.match(linea)
                if mt:
                    t_id = mt.group(3)
                    tarea_actual = {
                        "id": t_id,
                        "estado": mt.group(2),
                        "titulo": mt.group(4),
                        "fase_num": fase_actual["num"] if fase_actual else None,
                        "fase_id": fase_actual["id"] if fase_actual else None,
                        "fase_tag": fase_actual["tag"] if fase_actual else None,
                        "subfase_id": sf_actual["id"] if sf_actual else None,
                        "archivo": archivo.name,
                        "deps": [],
                        "acciones": [],
                        "body_lines": [],
                    }
                    tareas[t_id] = tarea_actual
                    tareas_lista.append(tarea_actual)
                    if sf_actual is not None:
                        sf_actual["tareas"].append(t_id)
                    continue

                if stripped == "---":
                    tarea_actual = None
                    continue

                md = PATRON_DEPENDE_DE.match(linea)
                if md:
                    deps = _parsear_lista_dependencias(md.group(1))
                    destino_deps = tarea_actual if tarea_actual is not None else sf_actual
                    if destino_deps is not None:
                        for d in deps:
                            if d not in destino_deps["deps"]:
                                destino_deps["deps"].append(d)

            if tarea_actual is not None:
                tarea_actual["body_lines"].append(linea)
                ma = PATRON_ACCION.match(linea)
                if ma and not en_bloque_codigo:
                    tarea_actual["acciones"].append({"estado": ma.group(1)})

    nodes = {}
    nodes.update(subfases)
    nodes.update(tareas)
    return {
        "fases": fases,
        "subfases": subfases,
        "tareas": tareas,
        "tareas_lista": tareas_lista,
        "nodes": nodes,
    }


def _encontrar_ciclos_dfs(vertices: list, adj: dict, limite: int = 500) -> list:
    """Encuentra todos los ciclos elementales dirigidos mediante Tarjan + Johnson con DFS."""
    ciclos = []
    vertices_ordenados = sorted(set(vertices))
    if not vertices_ordenados:
        return ciclos

    for v in vertices_ordenados:
        if v in adj.get(v, []):
            ciclos.append([v, v])
            if len(ciclos) >= limite:
                return ciclos

    def _tarjan_sccs(sub_nodes: set) -> list:
        idx_counter = 0
        indices = {}
        lowlink = {}
        stack = []
        on_stack = set()
        sccs = []

        def strongconnect(v: str) -> None:
            nonlocal idx_counter
            indices[v] = idx_counter
            lowlink[v] = idx_counter
            idx_counter += 1
            stack.append(v)
            on_stack.add(v)
            for w in adj.get(v, []):
                if w not in sub_nodes:
                    continue
                if w not in indices:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            if lowlink[v] == indices[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    sccs.append(comp)

        for node in sorted(sub_nodes):
            if node not in indices:
                strongconnect(node)
        return sccs

    for i, start in enumerate(vertices_ordenados):
        if len(ciclos) >= limite:
            break
        sub_nodes = set(vertices_ordenados[i:])
        sccs = _tarjan_sccs(sub_nodes)
        scc_start = next((set(comp) for comp in sccs if start in comp), None)
        if not scc_start:
            continue

        blocked = set()
        block_map = {u: set() for u in scc_start}
        path = []

        def unblock(u: str) -> None:
            blocked.discard(u)
            for w in list(block_map.get(u, ())):
                block_map[u].discard(w)
                if w in blocked:
                    unblock(w)

        def circuit(v: str) -> bool:
            if len(ciclos) >= limite:
                return False
            found = False
            path.append(v)
            blocked.add(v)
            for w in sorted(set(adj.get(v, []))):
                if w not in scc_start or w == v:
                    continue
                if w == start:
                    ciclos.append([*path, start])
                    found = True
                    if len(ciclos) >= limite:
                        break
                elif w not in blocked:
                    if circuit(w):
                        found = True
            if found:
                unblock(v)
            else:
                for w in adj.get(v, []):
                    if w in scc_start and w != v:
                        block_map[w].add(v)
            path.pop()
            return found

        circuit(start)

    return ciclos


def validar_dependencias(grafo: dict) -> dict:
    """Valida el DAG completo: recolecta todas las referencias inexistentes y todos los ciclos."""
    nodes = grafo["nodes"]
    subfases = grafo["subfases"]
    tareas = grafo["tareas"]

    referencias_inexistentes = []
    for node_id in [*subfases.keys(), *tareas.keys()]:
        node = nodes[node_id]
        for dep_id in node["deps"]:
            if dep_id not in nodes:
                referencias_inexistentes.append({
                    "origen": node_id,
                    "destino": dep_id,
                    "archivo": node["archivo"],
                })

    # Grafo explicito + contencion (una Subfase depende de que terminen sus Tareas hijas)
    adj_base = {node_id: [] for node_id in nodes}
    for node_id, node in nodes.items():
        for dep_id in node["deps"]:
            if dep_id in nodes and dep_id not in adj_base[node_id]:
                adj_base[node_id].append(dep_id)
    for sf_id, sf in subfases.items():
        for t_id in sf["tareas"]:
            if t_id in nodes and t_id not in adj_base[sf_id]:
                adj_base[sf_id].append(t_id)

    vertices = list(nodes.keys())
    ciclos = _encontrar_ciclos_dfs(vertices, adj_base)
    conjuntos_base = [set(c) for c in ciclos]

    # Detectar deadlocks cruzados cuando una Tarea hereda dependencias de su Subfase padre
    adj_efectivo = {u: list(vs) for u, vs in adj_base.items()}
    for t_id, t in tareas.items():
        sf_id = t.get("subfase_id")
        if sf_id and sf_id in subfases:
            for dep_id in subfases[sf_id]["deps"]:
                if dep_id in nodes and dep_id not in adj_efectivo[t_id]:
                    adj_efectivo[t_id].append(dep_id)

    for ciclo_eff in _encontrar_ciclos_dfs(vertices, adj_efectivo):
        conjunto_eff = set(ciclo_eff)
        if not any(base_set & conjunto_eff for base_set in conjuntos_base):
            ciclos.append(ciclo_eff)

    return {
        "valido": not referencias_inexistentes and not ciclos,
        "total_nodos": len(nodes),
        "referencias_inexistentes": referencias_inexistentes,
        "ciclos": ciclos,
    }


def calcular_next(grafo: dict, fase_filtro: str = None) -> dict:
    """Devuelve Tareas pendientes ([ ] o [/]) cuyas dependencias estan satisfechas ([X] o [-])."""
    fase_num_filtro = _normalizar_numero_fase(fase_filtro) if fase_filtro else None
    nodes = grafo["nodes"]
    subfases = grafo["subfases"]

    listas = []
    for t in grafo["tareas_lista"]:
        if fase_num_filtro is not None and t["fase_num"] != fase_num_filtro:
            continue
        if t["estado"] not in ESTADOS_PENDIENTES:
            continue

        deps_efectivas = list(t["deps"])
        sf_id = t.get("subfase_id")
        if sf_id and sf_id in subfases:
            for d in subfases[sf_id]["deps"]:
                if d not in deps_efectivas:
                    deps_efectivas.append(d)

        satisfechas = all(
            d in nodes and nodes[d]["estado"] in ESTADOS_SATISFECHOS
            for d in deps_efectivas
        )
        if not satisfechas:
            continue

        listas.append({
            "id": t["id"],
            "titulo": t["titulo"],
            "estado": t["estado"],
            "fase": t["fase_tag"],
            "subfase": sf_id,
            "archivo": t["archivo"],
            "depende_de": deps_efectivas,
            "parallelizable": False,
            "parallel_with": [],
        })

    por_subfase = {}
    for item in listas:
        sf_key = item["subfase"] or f"__sin_sf_{item['fase']}"
        por_subfase.setdefault(sf_key, []).append(item)

    grupos_paralelos = []
    for sf_key, items_sf in por_subfase.items():
        if len(items_sf) >= 2 and not sf_key.startswith("__sin_sf_"):
            ids_sf = [it["id"] for it in items_sf]
            for it in items_sf:
                pares = [
                    other_id
                    for other_id in ids_sf
                    if other_id != it["id"] and other_id not in it["depende_de"]
                ]
                it["parallelizable"] = len(pares) > 0
                it["parallel_with"] = pares
            grupos_paralelos.append({
                "subfase": sf_key,
                "tasks": ids_sf,
            })

    return {
        "fase": f"F{fase_num_filtro:02d}" if fase_num_filtro is not None else None,
        "next_tasks": listas,
        "parallel_groups": grupos_paralelos,
    }


def calcular_complejidad(grafo: dict, umbral: int = 8, fase_filtro: str = None) -> dict:
    """Calcula la complejidad determinista (1-10) y recomendacion de delegacion por Tarea."""
    fase_num_filtro = _normalizar_numero_fase(fase_filtro) if fase_filtro else None
    resultados = []

    for t in grafo["tareas_lista"]:
        if fase_num_filtro is not None and t["fase_num"] != fase_num_filtro:
            continue

        cuerpo = "\n".join(t["body_lines"])
        num_acciones = len(t["acciones"])
        num_deps = len(t["deps"])
        archivos_ref = _extraer_archivos_referenciados(cuerpo)
        num_archivos = len(archivos_ref)

        tiene_cerebro = ("🧠" in cuerpo) or bool(re.search(r"\*\*[^*\n]*Explicación\b", cuerpo, re.IGNORECASE))
        tiene_bombilla = ("💡" in cuerpo) or bool(re.search(r"\*\*[^*\n]*Cómo hacerlo\b", cuerpo, re.IGNORECASE))
        tiene_tests = bool(re.search(r"\*\*Tests(?:\s+de\s+la\s+Tarea)?\b|\bTest\s+Unitario\b", cuerpo, re.IGNORECASE))

        bloques_faltantes = []
        if not tiene_cerebro:
            bloques_faltantes.append("🧠")
        if not tiene_bombilla:
            bloques_faltantes.append("💡")
        if not tiene_tests:
            bloques_faltantes.append("Tests")

        penalizacion = 1 if bloques_faltantes else 0
        pts_acciones = min(4, num_acciones // 2)
        pts_deps = min(2, num_deps)
        pts_archivos = min(2, num_archivos // 2)
        score = max(1, min(10, 1 + pts_acciones + pts_deps + pts_archivos + penalizacion))

        if score >= umbral:
            recomendacion = "Dividir antes de construir"
        elif score <= 4:
            recomendacion = "N3 (Ejecutor)"
        else:
            recomendacion = "N2 (Especialista)"

        resultados.append({
            "id": t["id"],
            "titulo": t["titulo"],
            "estado": t["estado"],
            "fase": t["fase_tag"],
            "subfase": t["subfase_id"],
            "archivo": t["archivo"],
            "score": score,
            "recomendacion": recomendacion,
            "supera_umbral": score >= umbral,
            "desglose": {
                "base": 1,
                "acciones": pts_acciones,
                "num_acciones": num_acciones,
                "dependencias": pts_deps,
                "num_dependencias": num_deps,
                "archivos": pts_archivos,
                "num_archivos": num_archivos,
                "archivos_referenciados": archivos_ref,
                "falta_bloque_obligatorio": penalizacion,
                "bloques_faltantes": bloques_faltantes,
            },
        })

    return {
        "umbral": umbral,
        "fase": f"F{fase_num_filtro:02d}" if fase_num_filtro is not None else None,
        "tasks": resultados,
        "sobre_umbral": [item["id"] for item in resultados if item["supera_umbral"]],
    }


def agregar_nota_tarea(r: dict, tarea_id: str, mensaje: str, timestamp: str = None) -> Path:
    """Inserta o anexa una nota de ejecucion en una Tarea sin romper roll-up ni --verificar."""
    if not r["fases"].is_dir():
        return None

    marca_tiempo = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M")
    linea_nota = f"  - {marca_tiempo} — {mensaje.strip()}"

    with FileLock(r["raiz"], "board", timeout_s=15.0, owner="tablero", cmd=f"nota {tarea_id}"):
        for archivo in sorted(r["fases"].glob("F*.md")):
            expected_hash = sha256(archivo)
            texto_orig = archivo.read_text(encoding="utf-8")
            lineas = texto_orig.splitlines()
            en_indice_fase = False
            en_bloque_codigo = False
            tarea_idx = None

            for i, linea in enumerate(lineas):
                stripped = linea.strip()
                if stripped == MARCA_FASE_INICIO:
                    en_indice_fase = True
                    continue
                if stripped == MARCA_FASE_FIN:
                    en_indice_fase = False
                    continue
                if en_indice_fase:
                    continue
                if stripped.startswith("```"):
                    en_bloque_codigo = not en_bloque_codigo
                    continue
                if en_bloque_codigo:
                    continue

                mt = PATRON_TAREA.match(linea)
                if mt and mt.group(3) == tarea_id:
                    tarea_idx = i
                    break

            if tarea_idx is None:
                continue

            # Determinar el fin del bloque de la Tarea (antes de #### / ### / ## / --- / EOF)
            end_idx = len(lineas)
            en_bloque_codigo = False
            for j in range(tarea_idx + 1, len(lineas)):
                stripped = lineas[j].strip()
                if stripped.startswith("```"):
                    en_bloque_codigo = not en_bloque_codigo
                    continue
                if en_bloque_codigo:
                    continue
                if (
                    PATRON_TAREA.match(lineas[j])
                    or PATRON_SUBFASE.match(lineas[j])
                    or PATRON_FASE.match(lineas[j])
                    or re.match(r"^#{1,4}\s+", lineas[j])
                    or stripped == "---"
                ):
                    end_idx = j
                    break

            notas_idx = None
            en_bloque_codigo = False
            for j in range(tarea_idx + 1, end_idx):
                stripped = lineas[j].strip()
                if stripped.startswith("```"):
                    en_bloque_codigo = not en_bloque_codigo
                    continue
                if en_bloque_codigo:
                    continue
                if PATRON_NOTAS_EJECUCION.match(lineas[j]):
                    notas_idx = j
                    break

            if notas_idx is not None:
                ultima_nota_idx = notas_idx
                for k in range(notas_idx + 1, end_idx):
                    if lineas[k].strip() == "":
                        continue
                    if re.match(r"^\s{2,}[-*]\s+", lineas[k]):
                        ultima_nota_idx = k
                    else:
                        break
                lineas.insert(ultima_nota_idx + 1, linea_nota)
            else:
                insert_idx = end_idx
                while insert_idx > tarea_idx + 1 and lineas[insert_idx - 1].strip() == "":
                    insert_idx -= 1
                lineas.insert(insert_idx, linea_nota)
                lineas.insert(insert_idx, "- **Notas de ejecución:**")

            nuevo_texto = "\n".join(lineas).rstrip() + "\n"
            atomic_write_text(archivo, nuevo_texto, encoding="utf-8", expected_sha256=expected_hash)
            return archivo

    return None


# --- CLI ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tablero de project-suite: track, indice, rollup, dependencias y worktree.")
    ap.add_argument("--track", help="track a usar; por defecto, el activo")
    ap.add_argument("--json", action="store_true", help="emite salida en JSON (para --next, --complejidad y --validar-deps)")
    ap.add_argument("--fase", metavar="FNN", help="filtra por Fase (ej. F12) en --next o --complejidad")
    ap.add_argument("--umbral", type=int, default=8, help="umbral de complejidad para recomendar dividir (default: 8)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rutas", action="store_true", help="imprime las rutas resueltas en JSON")
    g.add_argument("--tracks", action="store_true", help="lista los tracks del repo")
    g.add_argument("--indice", action="store_true", help="regenera el indice del tablero")
    g.add_argument("--rollup", action="store_true", help="fuerza calculo de roll-up")
    g.add_argument("--verificar", action="store_true", help="sale 1 si el indice quedo viejo")
    g.add_argument("--partir", action="store_true", help="migra un tablero monolitico a fases/")
    g.add_argument("--worktree", metavar="FNN[/SFx.y]", help="crea rama y worktree para esa Fase o Subfase")
    g.add_argument("--sync", action="store_true", help="copia worktree -> repo principal con roll-up")
    g.add_argument("--validar-deps", action="store_true", help="valida el DAG de dependencias y reporta ciclos o refs rotas")
    g.add_argument("--next", action="store_true", help="lista Tareas pendientes listas para ejecutar segun dependencias")
    g.add_argument("--complejidad", action="store_true", help="calcula puntaje de complejidad (1-10) por Tarea")
    g.add_argument("--nota", nargs=2, metavar=("T-ID", "MENSAJE"), help="agrega una nota de ejecucion con timestamp a la Tarea")
    a = ap.parse_args(argv)

    if a.sync:
        wt = Path.cwd().resolve()
        while not (wt / ORIGEN).exists() and wt != wt.parent:
            wt = wt.parent
        aplicados, divergentes = sincronizar(wt)
        for rel in aplicados:
            print(f"  sync  {rel}")
        for rel in divergentes:
            print(f"DIVERGE {rel}: cambio en el repo principal desde el copiado; no se piso.")
        return 1 if divergentes else 0

    raiz = raiz_repo()
    if a.tracks:
        for t in tracks(raiz) or ["(layout plano: un solo plan)"]:
            print(t)
        return 0

    r = rutas(raiz, resolver_track(raiz, a.track))
    if a.rutas:
        print(json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()},
                         indent=2, ensure_ascii=False))
        return 0
    if a.rollup:
        modificados = 0
        if r["fases"].is_dir():
            for f in sorted(r["fases"].glob("F*.md")):
                if actualizar_rollup(f):
                    modificados += 1
                    print(f"  rollup {f.name}")
        print(f"Rollup completo: {modificados} archivos actualizados.")
        return 0
    if a.indice:
        print("indice actualizado" if escribir_indice(r) else "indice ya estaba al dia")
        return 0
    if a.verificar:
        if verificar_indice(r):
            print("OK: indice al dia")
            return 0
        print(
            f"el indice de {r['tablero']} o sus fases quedaron viejos. "
            "Corre: python scripts/tablero.py --indice"
        )
        return 1
    if a.partir:
        creados = partir(r)
        for p in creados:
            print(f"  creado  {p.relative_to(raiz)}")
        print(f"{len(creados)} Fases repartidas. Respaldo en {r['tablero'].name}.bak")
        return 0
    if a.worktree:
        destino = crear_worktree(r, a.worktree)
        print(f"worktree lista en {destino}")
        return 0
    if a.validar_deps:
        grafo = cargar_grafo_tablero(r)
        resultado = validar_dependencias(grafo)
        if a.json:
            print(json.dumps({"track": r["track"], **resultado}, indent=2, ensure_ascii=False))
        else:
            if resultado["valido"]:
                print(f"OK: DAG valido ({resultado['total_nodos']} nodos, sin ciclos ni referencias rotas).")
            else:
                print("ERROR: se detectaron problemas en el grafo de dependencias:")
                for ref in resultado["referencias_inexistentes"]:
                    print(f"  - Referencia inexistente: {ref['origen']} -> {ref['destino']} ({ref['archivo']})")
                for ciclo in resultado["ciclos"]:
                    print(f"  - Ciclo detectado: {' -> '.join(ciclo)}")
        return 0 if resultado["valido"] else 1
    if a.next:
        grafo = cargar_grafo_tablero(r)
        resultado = calcular_next(grafo, fase_filtro=a.fase)
        if a.json:
            print(json.dumps({"track": r["track"], **resultado}, indent=2, ensure_ascii=False))
        else:
            tareas_listas = resultado["next_tasks"]
            if not tareas_listas:
                print("No hay tareas pendientes con dependencias satisfechas.")
            else:
                print(f"Tareas listas para ejecutar ({len(tareas_listas)}):")
                for item in tareas_listas:
                    marca_par = (
                        f" [PARALELIZABLE con {', '.join(item['parallel_with'])}]"
                        if item["parallelizable"]
                        else ""
                    )
                    print(f"  - [{item['estado']}] {item['id']} ({item['subfase'] or item['fase']}) — {item['titulo']}{marca_par}")
                if resultado["parallel_groups"]:
                    print("\nGrupos paralelizables (misma Sub fase):")
                    for grp in resultado["parallel_groups"]:
                        print(f"  * {grp['subfase']}: {', '.join(grp['tasks'])}")
        return 0
    if a.complejidad:
        grafo = cargar_grafo_tablero(r)
        resultado = calcular_complejidad(grafo, umbral=a.umbral, fase_filtro=a.fase)
        if a.json:
            print(json.dumps({"track": r["track"], **resultado}, indent=2, ensure_ascii=False))
        else:
            if not resultado["tasks"]:
                print("No se encontraron tareas para evaluar complejidad.")
            else:
                print(f"Complejidad de Tareas (umbral dividir >= {resultado['umbral']}):")
                for item in resultado["tasks"]:
                    alerta = " [!]" if item["supera_umbral"] else ""
                    print(f"  - {item['id']} [{item['score']}/10] -> {item['recomendacion']}{alerta} — {item['titulo']}")
        return 0
    if a.nota:
        tarea_id, mensaje = a.nota
        archivo_mod = agregar_nota_tarea(r, tarea_id, mensaje)
        if archivo_mod is None:
            print(f"Error: Tarea '{tarea_id}' no encontrada.", file=sys.stderr)
            return 1
        print(f"Nota agregada a {tarea_id} en {archivo_mod.name}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
