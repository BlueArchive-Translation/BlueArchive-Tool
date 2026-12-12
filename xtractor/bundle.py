import io
import json
import multiprocessing
import os
import re
import tempfile
from os import path
from typing import Any, Dict, List, Optional, Tuple

from crcmanip.algorithm import apply_patch, consume
from crcmanip.crc import CRC32
from PIL import Image
from utils.console import ProgressBar


_SPLIT_RE = re.compile(r"^(.*)\.split(\d+)$", re.IGNORECASE)


def build_asset_index(extractor: "BundleExtractor", folder_path: str) -> Dict[str, List[dict]]:
    """一次性扫描文件夹，建立 {asset_name: [match_info, ...]} 索引。"""
    index: Dict[str, List[dict]] = {}
    extractor.search_unity_pack(folder_path, collect_index=index, collect_only=True)
    return index


def _bundle_replace_worker(task: tuple) -> tuple:
    """多进程 worker：一个目标 Bundle 仅加载、写回一次，避免并行覆盖。"""
    try:
        extractor = BundleExtractor()
        if len(task) == 3 and isinstance(task[1], list):
            target_filepath, replacements, crc_fix = task
            success = extractor._import_files_direct(target_filepath, replacements, crc_fix)
        elif len(task) == 6:
            _, target_filepath, match, asset_name, file_path, crc_fix = task
            success = extractor._import_file_direct(target_filepath, match, asset_name, file_path, crc_fix)
        else:
            target_filepath, match, asset_name, file_path, crc_fix = task
            success = extractor._import_file_direct(target_filepath, match, asset_name, file_path, crc_fix)
        return target_filepath, bool(success), "" if success else "资源替换失败"
    except Exception as exc:
        return task[0] if task else "", False, f"{type(exc).__name__}: {exc}"


class BundleExtractor:
    """基于项目内 UnityPy 的 Unity 资源扫描、导出和替换器。"""
    MAIN_EXTRACT_TYPES = [
        "Texture2D", "Sprite", "AudioClip", "Font", "TextAsset",
        "Mesh", "VideoClip", "MonoBehaviour", "Shader",
    ]
    _EXPORT_FORMAT = {
        "Texture2D": "png", "Sprite": "png", "AudioClip": "audio",
        "TextAsset": "txt", "Font": "font", "VideoClip": "raw",
        "Mesh": "obj", "MonoBehaviour": "json", "Shader": "shader",
    }

    def __init__(self, install_dir: str = "tools") -> None:
        # 保留旧构造参数以兼容现有调用；UnityPy 从项目根目录直接导入。
        self.install_dir = install_dir

    @staticmethod
    def _print_error(message: str, exc: Optional[Exception] = None) -> None:
        if exc is None:
            print(f"[BundleExtractor][ERROR] {message}")
        else:
            print(f"[BundleExtractor][ERROR] {message}: {type(exc).__name__}: {exc}")

    @staticmethod
    def _print_warning(message: str) -> None:
        print(f"[BundleExtractor][WARNING] {message}")

    @staticmethod
    def _print_info(message: str) -> None:
        print(f"[BundleExtractor] {message}")

    @staticmethod
    def _unitypy():
        try:
            import UnityPy
            return UnityPy
        except Exception as exc:
            raise RuntimeError(
                "项目内 UnityPy 无法加载，请先安装 requirements.txt 中的 UnityPy 依赖。"
                f"原始错误: {type(exc).__name__}: {exc}"
            ) from exc

    @staticmethod
    def _split_base(filepath: str) -> str:
        match = _SPLIT_RE.match(filepath)
        return match.group(1) if match else filepath

    @classmethod
    def _is_split_path(cls, filepath: str) -> bool:
        return _SPLIT_RE.match(filepath) is not None

    @staticmethod
    def _same_path(left: str, right: str) -> bool:
        return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))

    @classmethod
    def _list_asset_files(cls, pack_path: str) -> List[str]:
        """列出可解析文件；每组 split 文件只加载一次，且从最小分片开始。"""
        if os.path.isfile(pack_path):
            match = _SPLIT_RE.match(pack_path)
            if not match:
                return [pack_path]
            base_path = match.group(1)
            folder = path.dirname(pack_path) or "."
            split_files = []
            for filename in os.listdir(folder):
                split_match = _SPLIT_RE.match(path.join(folder, filename))
                if split_match and cls._same_path(split_match.group(1), base_path):
                    split_files.append((int(split_match.group(2)), path.join(folder, filename)))
            split_files.sort(key=lambda item: item[0])
            if not split_files or split_files[0][0] != 0 or any(index != number for number, (index, _) in enumerate(split_files)):
                cls._print_warning(f"分片文件不完整，无法作为完整 Assets 解析: {base_path}")
                return []
            return [split_files[0][1]]
        files: List[str] = []
        split_groups: Dict[str, List[Tuple[int, str]]] = {}
        for root, _, filenames in os.walk(pack_path):
            for filename in filenames:
                full_path = os.path.join(root, filename)
                lower = filename.lower()
                if lower.endswith((".ress", ".resource")):
                    continue
                match = _SPLIT_RE.match(full_path)
                if match:
                    split_groups.setdefault(match.group(1), []).append((int(match.group(2)), full_path))
                else:
                    files.append(full_path)
        for base_path, segments in split_groups.items():
            segments.sort(key=lambda item: item[0])
            if segments[0][0] != 0 or any(index != number for number, (index, _) in enumerate(segments)):
                cls._print_warning(f"分片文件不完整，无法作为完整 Assets 解析: {base_path}")
                continue
            files.append(segments[0][1])
        files.sort()
        return files

    @staticmethod
    def _object_name(obj: Any) -> str:
        try:
            name = obj.peek_name()
            if name is not None:
                return str(name)
        except Exception:
            pass
        try:
            data = obj.read()
            return str(getattr(data, "m_Name", "") or "")
        except Exception:
            return ""

    @classmethod
    def _object_info(cls, obj: Any, source_path: str) -> dict:
        assets_file = getattr(obj, "assets_file", None)
        entry = getattr(assets_file, "name", "") if assets_file is not None else ""
        return {
            "path_id": int(getattr(obj, "path_id", 0)),
            "entry": path.basename(str(entry)) if entry else "",
            "type": getattr(getattr(obj, "type", None), "name", str(getattr(obj, "type", ""))),
            "size": int(getattr(obj, "byte_size", 0)),
            "name": cls._object_name(obj),
            "source_path": source_path,
        }

    @classmethod
    def _load_environment(cls, file_path: str):
        if not os.path.isfile(file_path):
            raise FileNotFoundError(file_path)
        if os.path.getsize(file_path) < 20 and not cls._is_split_path(file_path):
            raise ValueError("文件过小，不是可解析的 Unity 资源")
        return cls._unitypy().load(file_path)

    def search_unity_pack(
        self,
        pack_path: str,
        data_type: Optional[List[str]] = None,
        data_name: Optional[List[str]] = None,
        condition_connect: bool = False,
        read_obj_anyway: bool = False,
        _workers: int = 8,
        collect_index: Optional[Dict[str, List[dict]]] = None,
        collect_only: bool = False,
    ) -> List[Any]:
        """使用 UnityPy 扫描文件或目录，返回真实 ObjectReader 实例。"""
        if not os.path.exists(pack_path):
            self._print_error(f"扫描源不存在: {pack_path}")
            return []
        files = self._list_asset_files(pack_path)
        if os.path.isdir(pack_path):
            self._print_info(f"扫描文件数量: {len(files)}")
        result_objects: List[Any] = []
        for file_path in files:
            try:
                env = self._load_environment(file_path)
                objects = env.objects
            except Exception as exc:
                self._print_warning(f"UnityPy 无法解析，已跳过: {file_path} ({type(exc).__name__}: {exc})")
                continue
            file_objects: List[Any] = []
            for obj in objects:
                try:
                    info = self._object_info(obj, file_path)
                    if collect_index is not None and info["name"]:
                        collect_index.setdefault(info["name"], []).append(info)
                    if collect_only:
                        continue
                    type_passed = not data_type or info["type"] in data_type
                    name_passed = not data_name or info["name"] in data_name
                    if condition_connect or read_obj_anyway:
                        if not (type_passed and name_passed):
                            continue
                    elif not type_passed:
                        continue
                    file_objects.append(obj)
                except Exception as exc:
                    self._print_warning(f"读取对象信息失败: {file_path} ({type(exc).__name__}: {exc})")
            if file_objects:
                self._print_info(f"找到资源: {file_path} 数量:{len(file_objects)}")
                result_objects.extend(file_objects)
        return result_objects

    def _patch_crc(self, filepath: str, original_crc_int: int) -> bool:
        """在文件末尾追加 CRC patch，使最终 CRC 恢复为原始 CRC。"""
        try:
            codec_before = CRC32()
            with open(filepath, "rb") as file:
                consume(codec_before, file)
            current_crc = codec_before.digest()
            self._print_info(
                f"CRC 修补: {os.path.basename(filepath)} | "
                f"Expected=0x{original_crc_int:08X} Current=0x{current_crc:08X}"
            )
            if current_crc == original_crc_int:
                self._print_info("文件 CRC 未发生变化，无需 Patch")
                return True
            with open(filepath, "rb") as file:
                data = file.read()
            output_io = io.BytesIO()
            apply_patch(
                crc=CRC32(), target_checksum=original_crc_int,
                input_handle=io.BytesIO(data), output_handle=output_io,
                target_pos=len(data), overwrite=False,
            )
            with open(filepath, "wb") as file:
                file.write(output_io.getvalue())
            codec_after = CRC32()
            with open(filepath, "rb") as file:
                consume(codec_after, file)
            final_crc = codec_after.digest()
            if final_crc != original_crc_int:
                self._print_error(
                    f"CRC Patch 失败: {filepath} Expected=0x{original_crc_int:08X} Final=0x{final_crc:08X}"
                )
                return False
            self._print_info(f"CRC Patch 成功: 0x{final_crc:08X}")
            return True
        except Exception as exc:
            self._print_error(f"CRC 修补失败: {filepath}", exc)
            return False

    @staticmethod
    def _safe_name(name: str, fallback: str) -> str:
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name or "")).strip().rstrip(".")
        return name or fallback

    @staticmethod
    def _json_default(value: Any):
        if isinstance(value, bytes):
            return {"__bytes_base64__": __import__("base64").b64encode(value).decode("ascii")}
        if isinstance(value, (set, tuple)):
            return list(value)
        enum_value = getattr(value, "value", None)
        if enum_value is not None:
            return enum_value
        if hasattr(value, "__dict__"):
            return {
                key: item for key, item in vars(value).items()
                if key not in {"object_reader", "assets_file", "reader", "environment"} and not key.startswith("_")
            }
        return str(value)

    @staticmethod
    def _image_bytes(image: Image.Image) -> bytes:
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    @classmethod
    def _export_object(cls, obj: Any) -> List[Tuple[str, bytes]]:
        """将 UnityPy 对象导出为一个或多个文件，返回 (文件名, 文件内容)。"""
        obj_type = obj.type.name
        data = obj.read()
        name = cls._safe_name(getattr(data, "m_Name", "") or cls._object_name(obj), f"{obj_type}_{obj.path_id}")
        if obj_type in ("Texture2D", "Sprite"):
            return [(name + ".png", cls._image_bytes(data.image))]
        if obj_type == "AudioClip":
            samples = data.samples
            exported = []
            for sample_name, sample_data in samples.items():
                exported.append((cls._safe_name(sample_name, name + ".audio"), bytes(sample_data)))
            return exported
        if obj_type == "TextAsset":
            raw = data.m_Script
            raw = raw.encode("utf-8", "surrogateescape") if isinstance(raw, str) else bytes(raw)
            return [(name + ".txt", raw)]
        if obj_type == "Font":
            raw = bytes(data.m_FontData or [])
            ext = ".otf" if raw[:4] == b"OTTO" else ".ttf"
            return [(name + ext, raw)] if raw else []
        if obj_type == "VideoClip":
            from UnityPy.helpers.ResourceReader import get_resource_data
            resource = data.m_ExternalResources
            raw = get_resource_data(resource.m_Source, obj.assets_file, resource.m_Offset, resource.m_Size)
            return [(name + ".dat", raw)]
        if obj_type == "Mesh":
            raw = data.export(format="obj")
            return [(name + ".obj", raw.encode("utf-8"))] if isinstance(raw, str) and raw else []
        if obj_type == "MonoBehaviour":
            tree = obj.parse_as_dict(check_read=False)
            raw = json.dumps(tree, ensure_ascii=False, indent=2, default=cls._json_default).encode("utf-8")
            return [(name + ".json", raw)]
        if obj_type == "Shader":
            raw = data.export()
            return [(name + ".shader", raw.encode("utf-8"))] if isinstance(raw, str) else []
        return [(name + ".dat", obj.get_raw_data())]

    def extract_bundle(
        self,
        res_path: str,
        extract_types: Optional[List[str]] = None,
        extract_root: str = "output",
        use_type_subdir: bool = True,
        auto_rename_suffix: Optional[List[str]] = None,
        strict: bool = False,
    ) -> None:
        """使用项目内 UnityPy 提取 Bundle 或目录中的指定资源类型。"""
        try:
            if not os.path.exists(res_path):
                self._print_error(f"提取源不存在: {res_path}")
                return
            types_to_extract = extract_types or self.MAIN_EXTRACT_TYPES
            suffix_types = set(types_to_extract if auto_rename_suffix is None else auto_rename_suffix)
            extract_root = os.path.abspath(extract_root)
            os.makedirs(extract_root, exist_ok=True)
            files = self._list_asset_files(res_path)
            self._print_info(f"开始提取: {res_path} | 输出: {extract_root} | 文件数: {len(files)}")
            success_by_type = {item: 0 for item in types_to_extract}
            seen_targets = set()
            for file_path in files:
                try:
                    env = self._load_environment(file_path)
                    objects = env.objects
                except Exception as exc:
                    message = f"解析资源失败: {file_path} ({type(exc).__name__}: {exc})"
                    self._print_warning(message)
                    if strict:
                        raise RuntimeError(message) from exc
                    continue
                for obj in objects:
                    obj_type = obj.type.name
                    if obj_type not in success_by_type:
                        continue
                    try:
                        exports = self._export_object(obj)
                        if not exports:
                            continue
                        extract_folder = path.join(extract_root, obj_type) if use_type_subdir else extract_root
                        os.makedirs(extract_folder, exist_ok=True)
                        for filename, raw in exports:
                            base_name = self._safe_name(filename, f"{obj_type}_{obj.path_id}.dat")
                            if obj_type not in suffix_types:
                                base_name = path.splitext(base_name)[0]
                            target_path = path.join(extract_folder, base_name)
                            if target_path in seen_targets or path.exists(target_path):
                                self._print_warning(f"目标文件已存在，跳过: {target_path}")
                                continue
                            with open(target_path, "wb") as output:
                                output.write(raw)
                            seen_targets.add(target_path)
                            success_by_type[obj_type] += 1
                    except Exception as exc:
                        message = f"导出资源失败: {file_path} PathID={getattr(obj, 'path_id', '?')} Type={obj_type}: {exc}"
                        self._print_error(message)
                        if strict:
                            raise
            for obj_type, count in success_by_type.items():
                self._print_info(f"{obj_type}: 成功提取 {count} 个资源")
        except Exception as exc:
            self._print_error(f"提取 Bundle 失败: {res_path}", exc)
            if strict:
                raise

    def multiprocess_extract_worker(
        self,
        tasks: multiprocessing.Queue,
        extract_types: Optional[List[str]],
        extract_root: str = "output",
        use_type_subdir: bool = True,
        auto_rename_suffix: Optional[List[str]] = None,
    ) -> None:
        """消费 tasks 队列中的 bundle 路径。"""
        while True:
            try:
                bundle_path = tasks.get_nowait()
            except Exception:
                break
            try:
                ProgressBar.item_text(path.basename(bundle_path))
                self.extract_bundle(bundle_path, extract_types, extract_root, use_type_subdir, auto_rename_suffix)
            except Exception as exc:
                self._print_error(f"多进程提取失败: {bundle_path}", exc)

    def _collect_matches(self, folder_path: str, asset_name: str, asset_index: Optional[Dict[str, List[dict]]]) -> List[dict]:
        if asset_index is not None:
            return [item for item in asset_index.get(asset_name, []) if item.get("source_path")]
        index: Dict[str, List[dict]] = {}
        self.search_unity_pack(
            folder_path, data_name=[asset_name], condition_connect=True,
            collect_index=index, collect_only=True,
        )
        return index.get(asset_name, [])

    @staticmethod
    def _find_match_object(env: Any, match: dict, asset_name: str):
        wanted_path_id = str(match.get("path_id", ""))
        wanted_entry = path.basename(str(match.get("entry", ""))).lower()
        wanted_type = str(match.get("type", ""))
        for obj in env.objects:
            if wanted_path_id and str(obj.path_id) != wanted_path_id:
                continue
            if wanted_type and obj.type.name != wanted_type:
                continue
            if asset_name and BundleExtractor._object_name(obj) != asset_name:
                continue
            if wanted_entry:
                entry = path.basename(str(getattr(obj.assets_file, "name", ""))).lower()
                if entry != wanted_entry:
                    continue
            return obj
        return None

    @staticmethod
    def _get_sprite_render_data(sprite_data: Any):
        render_data = sprite_data.m_RD
        atlas = None
        if getattr(sprite_data, "m_SpriteAtlas", None):
            atlas = sprite_data.m_SpriteAtlas.deref_parse_as_object()
        elif getattr(sprite_data, "m_AtlasTags", None) and sprite_data.assets_file:
            for atlas_reader in sprite_data.assets_file.objects.values():
                if atlas_reader.type.name == "SpriteAtlas" and atlas_reader.peek_name() == sprite_data.m_AtlasTags[0]:
                    atlas = atlas_reader.parse_as_object()
                    break
        if atlas is not None and sprite_data.m_RenderDataKey:
            render_data = next(value for key, value in atlas.m_RenderDataMap if key == sprite_data.m_RenderDataKey)
        return render_data

    @classmethod
    def _replace_sprite_image(cls, sprite_data: Any, image: Image.Image) -> None:
        render_data = cls._get_sprite_render_data(sprite_data)
        rect = render_data.textureRect
        left, top = int(round(rect.x)), int(round(rect.y))
        width, height = max(1, int(round(rect.width))), max(1, int(round(rect.height)))
        settings_raw = int(render_data.settingsRaw)
        packed = bool(settings_raw & 1)
        rotation = (settings_raw >> 2) & 0xF
        patch = image.convert("RGBA")
        if packed:
            transpose = Image.Transpose
            if rotation == 1:
                patch = patch.transpose(transpose.FLIP_LEFT_RIGHT)
            elif rotation == 2:
                patch = patch.transpose(transpose.FLIP_TOP_BOTTOM)
            elif rotation == 3:
                patch = patch.transpose(transpose.ROTATE_180)
            elif rotation == 4:
                patch = patch.transpose(transpose.ROTATE_90)
        if patch.size != (width, height):
            patch = patch.resize((width, height), Image.Resampling.LANCZOS)
        texture_reader = render_data.texture.deref()
        texture_data = texture_reader.read()
        texture_image = texture_data.image.copy()
        alpha_pointer = getattr(render_data, "alphaTexture", None)
        if alpha_pointer:
            color_patch = patch.convert(texture_image.mode if texture_image.mode in ("RGB", "RGBA") else "RGB")
            texture_image.paste(color_patch, (left, top))
            texture_data.image = texture_image
            texture_data.save()
            alpha_reader = alpha_pointer.deref()
            alpha_data = alpha_reader.read()
            alpha_image = alpha_data.image.convert("L")
            alpha_image.paste(patch.getchannel("A"), (left, top))
            alpha_data.image = alpha_image
            alpha_data.save()
        else:
            texture_image = texture_image.convert("RGBA")
            texture_image.paste(patch, (left, top))
            texture_data.image = texture_image
            texture_data.save()

    @staticmethod
    def _set_video_resource(obj: Any, data: Any, raw: bytes) -> None:
        assets_file = obj.assets_file
        cab = assets_file.get_writeable_cab()
        if cab is None:
            raise RuntimeError("VideoClip 外置资源替换需要目标位于可写的 AssetBundle 中")
        offset = cab.Length
        cab.Position = offset
        cab.write_bytes(raw)
        resource = data.m_ExternalResources
        resource.m_Source = cab.path
        resource.m_Offset = offset
        resource.m_Size = len(raw)
        data.save()

    @classmethod
    def _replace_object_data(cls, obj: Any, new_data: Any) -> None:
        obj_type = obj.type.name
        if obj_type == "MonoBehaviour":
            if not isinstance(new_data, dict):
                raise TypeError("MonoBehaviour 替换数据必须是 dict")
            obj.save_typetree(new_data)
            return
        data = obj.read()
        if obj_type == "TextAsset":
            data.m_Script = new_data.decode("utf-8", "surrogateescape") if isinstance(new_data, bytes) else str(new_data)
            data.save()
            return
        if obj_type in ("Texture2D", "Sprite"):
            if isinstance(new_data, Image.Image):
                image = new_data.copy()
            elif isinstance(new_data, (bytes, bytearray, list)):
                image = Image.open(io.BytesIO(bytes(new_data)))
            else:
                raise TypeError("Texture2D/Sprite 替换数据必须是 PIL.Image 或图片字节")
            if obj_type == "Texture2D":
                data.image = image
                data.save()
            else:
                cls._replace_sprite_image(data, image)
            return
        if obj_type == "Font":
            raw = bytes(new_data) if not isinstance(new_data, str) else new_data.encode("utf-8")
            data.m_FontData = list(raw)
            data.save()
            return
        if obj_type == "AudioClip":
            raw = bytes(new_data) if not isinstance(new_data, str) else new_data.encode("utf-8")
            data.m_AudioData = list(raw)
            data.m_Resource = None
            data.save()
            return
        if obj_type == "VideoClip":
            raw = bytes(new_data) if not isinstance(new_data, str) else new_data.encode("utf-8")
            cls._set_video_resource(obj, data, raw)
            return
        if isinstance(new_data, (bytes, bytearray, list)):
            obj.set_raw_data(bytes(new_data))
            return
        raise TypeError(f"不支持的资源类型或数据格式: type={obj_type}, data={type(new_data).__name__}")

    @classmethod
    def _replace_object_from_file(cls, obj: Any, file_path: str) -> None:
        obj_type = obj.type.name
        with open(file_path, "rb") as source:
            raw = source.read()
        if obj_type == "MonoBehaviour":
            payload = json.loads(raw.decode("utf-8"))
            cls._replace_object_data(obj, payload)
        elif obj_type in ("Texture2D", "Sprite"):
            with Image.open(io.BytesIO(raw)) as image:
                cls._replace_object_data(obj, image.copy())
        else:
            cls._replace_object_data(obj, raw)

    @classmethod
    def _write_environment(cls, env: Any, filepath: str, original_crc: Optional[int] = None, crc_fix: bool = False) -> None:
        """保存 UnityPy 修改结果；split Assets 文件按原始分片长度回写。"""
        base_path = cls._split_base(filepath)
        with tempfile.TemporaryDirectory(prefix="unitypy_save_") as temp_dir:
            env.save(pack="original", out_path=temp_dir)
            saved_path = path.join(temp_dir, path.basename(base_path))
            if not path.isfile(saved_path):
                candidates = [path.join(temp_dir, name) for name in os.listdir(temp_dir) if path.isfile(path.join(temp_dir, name))]
                if len(candidates) != 1:
                    raise RuntimeError(f"UnityPy 保存结果不明确: {candidates}")
                saved_path = candidates[0]
            if cls._is_split_path(filepath):
                with open(saved_path, "rb") as source:
                    payload = source.read()
                folder = path.dirname(filepath)
                split_paths = []
                for filename in os.listdir(folder):
                    match = _SPLIT_RE.match(path.join(folder, filename))
                    if match and cls._same_path(match.group(1), base_path):
                        split_paths.append((int(match.group(2)), path.join(folder, filename)))
                split_paths.sort(key=lambda item: item[0])
                if not split_paths:
                    split_paths = [(0, filepath)]
                offset = 0
                remaining_segments = []
                for index, (segment_number, segment_path) in enumerate(split_paths):
                    if offset >= len(payload):
                        remaining_segments.extend(item_path for _, item_path in split_paths[index:])
                        break
                    old_size = path.getsize(segment_path)
                    chunk = payload[offset:offset + old_size] if index < len(split_paths) - 1 else payload[offset:]
                    offset += len(chunk)
                    temp_segment = segment_path + ".unitypy.tmp"
                    with open(temp_segment, "wb") as output:
                        output.write(chunk)
                    os.replace(temp_segment, segment_path)
                for segment_path in remaining_segments:
                    if path.exists(segment_path):
                        os.remove(segment_path)
                if offset < len(payload):
                    next_index = split_paths[-1][0] + 1
                    next_path = f"{base_path}.split{next_index}"
                    with open(next_path, "wb") as output:
                        output.write(payload[offset:])
                return
            if crc_fix and original_crc is not None and not cls._patch_crc_static(saved_path, original_crc):
                raise RuntimeError(f"UnityPy 保存后 CRC 修补失败: {filepath}")
            os.replace(saved_path, filepath)

    @staticmethod
    def _patch_crc_static(filepath: str, original_crc_int: int) -> bool:
        return BundleExtractor()._patch_crc(filepath, original_crc_int)

    def _replace_matches_with_data(self, filepath: str, replacements: List[Tuple[dict, str, Any]], crc_fix: bool) -> bool:
        try:
            original_crc = None
            if crc_fix and not self._is_split_path(filepath):
                codec = CRC32()
                with open(filepath, "rb") as source:
                    consume(codec, source)
                original_crc = codec.digest()
            env = self._load_environment(filepath)
            for match, asset_name, new_data in replacements:
                obj = self._find_match_object(env, match, asset_name)
                if obj is None:
                    raise LookupError(f"UnityPy 中未找到目标对象: {asset_name} / PathID={match.get('path_id')}")
                self._replace_object_data(obj, new_data)
            self._write_environment(env, filepath, original_crc, crc_fix)
            self._print_info(f"资源批量修改成功: {os.path.basename(filepath)} ({len(replacements)} 项)")
            return True
        except Exception as exc:
            self._print_error(f"批量修改资源失败: {filepath}", exc)
            return False

    def _import_files_direct(self, filepath: str, replacements: List[Tuple[str, dict, str]], crc_fix: bool) -> bool:
        try:
            if not path.isfile(filepath):
                raise FileNotFoundError(f"目标 Unity 文件不存在: {filepath}")
            original_crc = None
            if crc_fix and not self._is_split_path(filepath):
                codec = CRC32()
                with open(filepath, "rb") as source:
                    consume(codec, source)
                original_crc = codec.digest()
            env = self._load_environment(filepath)
            for asset_name, match, source_file in replacements:
                if not path.isfile(source_file):
                    raise FileNotFoundError(f"替换文件不存在: {source_file}")
                obj = self._find_match_object(env, match, asset_name)
                if obj is None:
                    raise LookupError(f"UnityPy 中未找到目标对象: {asset_name} / PathID={match.get('path_id')}")
                self._replace_object_from_file(obj, source_file)
            self._write_environment(env, filepath, original_crc, crc_fix)
            self._print_info(f"资源批量替换成功: {os.path.basename(filepath)} ({len(replacements)} 项)")
            return True
        except Exception as exc:
            self._print_error(f"批量导入资源失败: {filepath}", exc)
            return False

    def modify_and_replace(
        self,
        folder_path: str,
        asset_name: str,
        new_data: Any,
        asset_index: Optional[Dict[str, List[dict]]] = None,
        crc_fix: bool = True,
    ) -> None:
        try:
            matches = self._collect_matches(folder_path, asset_name, asset_index)
            if not matches:
                self._print_warning(f"未找到资源: {asset_name}")
                return
            grouped: Dict[str, List[Tuple[dict, str, Any]]] = {}
            for match in matches:
                filepath = match.get("source_path", "")
                if filepath:
                    grouped.setdefault(filepath, []).append((match, asset_name, new_data))
            for filepath, replacements in grouped.items():
                self._replace_matches_with_data(filepath, replacements, crc_fix)
        except Exception as exc:
            self._print_error(f"修改资源失败: {asset_name}", exc)

    def replace_asset_from_file(
        self,
        folder_path: str,
        asset_name: str,
        file_path: str,
        crc_fix: bool = True,
        asset_index: Optional[Dict[str, List[dict]]] = None,
    ) -> None:
        """将 file_path 中的资源替换进单个 Bundle 或 Bundle 目录。"""
        try:
            if not path.isfile(file_path):
                self._print_error(f"替换文件不存在: {file_path}")
                return
            matches = self._collect_matches(folder_path, asset_name, asset_index)
            if not matches:
                self._print_warning(f"未找到资源: {asset_name}")
                return
            grouped: Dict[str, List[Tuple[str, dict, str]]] = {}
            for match in matches:
                filepath = match.get("source_path", "")
                if filepath:
                    grouped.setdefault(filepath, []).append((asset_name, match, file_path))
            for filepath, replacements in grouped.items():
                self._import_files_direct(filepath, replacements, crc_fix)
        except Exception as exc:
            self._print_error(f"替换资源失败: {asset_name}", exc)

    def _import_single_asset(self, filepath: str, match: dict, asset_name: str, new_data: Any, crc_fix: bool = True) -> bool:
        return self._replace_matches_with_data(filepath, [(match, asset_name, new_data)], crc_fix)

    def _import_file_direct(self, filepath: str, match: dict, asset_name: str, file_path: str, crc_fix: bool) -> bool:
        return self._import_files_direct(filepath, [(asset_name, match, file_path)], crc_fix)
