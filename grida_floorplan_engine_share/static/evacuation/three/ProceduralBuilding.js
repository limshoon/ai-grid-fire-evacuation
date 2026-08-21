import * as THREE from "three";
import { OrbitControls } from "../../vendor/three/OrbitControls.js";
import { RouteRibbon } from "./RouteRibbon.js";

const WALL_TYPES = new Set(["ExteriorWall", "InteriorWall", "FireRatedWall"]);
const OBSTACLE_TYPES = new Set([
  "Furniture",
  "FixedEquipment",
  "StorageRack",
  "SanitaryFixture",
]);

const USE_COLORS = {
  "기숙사형 주거시설": "#c8d7ce",
  업무시설: "#becbd8",
  학교: "#d8cfad",
  의료시설: "#bfd8d7",
  판매시설: "#d5c5d9",
  물류창고: "#c9c9bd",
  숙박시설: "#d8c9bf",
  도서관: "#c8d2bd",
  연구시설: "#bfcdd7",
  "문화·집회시설": "#d8c7b4",
};

function polygonBounds(polygon) {
  const xs = polygon.map((point) => Number(point[0]));
  const ys = polygon.map((point) => Number(point[1]));
  return {
    minX: Math.min(...xs),
    maxX: Math.max(...xs),
    minY: Math.min(...ys),
    maxY: Math.max(...ys),
  };
}

function disposeMaterial(material) {
  if (!material) return;
  Object.values(material).forEach((value) => {
    if (value?.isTexture) value.dispose();
  });
  material.dispose?.();
}

function disposeGroup(group) {
  group.traverse((child) => {
    child.geometry?.dispose?.();
    if (Array.isArray(child.material)) {
      child.material.forEach(disposeMaterial);
    } else {
      disposeMaterial(child.material);
    }
  });
  group.clear();
}

function labelTexture(text, color = "#17211b") {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 96;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "rgba(255,255,255,0.9)";
  context.roundRect(4, 8, 504, 80, 14);
  context.fill();
  context.strokeStyle = "rgba(23,33,27,0.2)";
  context.stroke();
  context.fillStyle = color;
  context.font = "700 26px Arial";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(String(text).slice(0, 34), 256, 49);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

export class ProceduralBuildingScene {
  constructor(host, onStatus = () => {}) {
    this.host = host;
    this.onStatus = onStatus;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#eaf0ed");
    this.camera = new THREE.OrthographicCamera(-10, 10, 10, -10, 0.1, 250);
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    this.renderer.setSize(1920, 1080, false);
    this.renderer.setPixelRatio(1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.domElement.className = "evacuation-webgl-canvas";
    this.renderer.domElement.setAttribute("aria-label", "절차적으로 생성된 3D 대피 모델");
    this.host.replaceChildren(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = true;
    this.controls.maxPolarAngle = Math.PI * 0.48;
    this.controls.minZoom = 0.45;
    this.controls.maxZoom = 4;

    this.root = new THREE.Group();
    this.root.name = "CurrentProceduralBuilding";
    this.scene.add(this.root);
    this.routeRibbon = new RouteRibbon(this.scene, (point, elevation) =>
      this.toWorld(point, elevation),
    );
    this.candidateRibbon = new RouteRibbon(this.scene, (point, elevation) =>
      this.toWorld(point, elevation),
    );
    this.hazardGroup = new THREE.Group();
    this.hazardGroup.name = "DynamicHazardLayer";
    this.scene.add(this.hazardGroup);

    this.lastFrameTime = performance.now();
    this.elapsedTime = 0;
    this.frameDeltas = [];
    this.visible = false;
    this.playing = true;
    this.followCamera = false;
    this.labelsVisible = true;
    this.hazardsVisible = true;
    this.candidatesVisible = false;
    this.wallOpacity = 0.9;
    this.modelBounds = null;
    this.modelCenterMm = [0, 0];
    this.modelScale = 0.001;
    this.stats = {};
    this.wallMaterials = [];
    this.labelSprites = [];
    this.hazardMeshes = [];
    this.animationFrame = null;

    const hemisphere = new THREE.HemisphereLight("#ffffff", "#738078", 2.15);
    this.scene.add(hemisphere);
    const sun = new THREE.DirectionalLight("#fff7e9", 2.6);
    sun.position.set(16, 28, 12);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    this.scene.add(sun);
    const fill = new THREE.DirectionalLight("#b8d8ff", 0.8);
    fill.position.set(-12, 18, -14);
    this.scene.add(fill);
    this.grid = new THREE.GridHelper(120, 60, "#bac7c0", "#d9e1dc");
    this.grid.position.y = -0.03;
    this.scene.add(this.grid);
    this.animate = this.animate.bind(this);
    this.animate();
  }

  toWorld(point, elevation = 0) {
    return new THREE.Vector3(
      (Number(point[0]) - this.modelCenterMm[0]) * this.modelScale,
      elevation,
      (Number(point[1]) - this.modelCenterMm[1]) * this.modelScale,
    );
  }

  shapeFromPolygon(polygon) {
    const world = polygon.map((point) => this.toWorld(point));
    const shape = new THREE.Shape();
    world.forEach((point, index) => {
      if (index === 0) shape.moveTo(point.x, -point.z);
      else shape.lineTo(point.x, -point.z);
    });
    shape.closePath();
    return shape;
  }

  addPolygonPrism(
    polygon,
    height,
    baseY,
    color,
    name,
    opacity = 1,
    roughness = 0.82,
  ) {
    if (!Array.isArray(polygon) || polygon.length < 3) return null;
    const geometry = new THREE.ExtrudeGeometry(this.shapeFromPolygon(polygon), {
      depth: height,
      bevelEnabled: false,
      curveSegments: 1,
    });
    geometry.rotateX(-Math.PI / 2);
    const material = new THREE.MeshStandardMaterial({
      color,
      roughness,
      transparent: opacity < 1,
      opacity,
      depthWrite: opacity >= 0.65,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.y = baseY;
    mesh.name = name;
    mesh.receiveShadow = true;
    mesh.castShadow = height > 0.25;
    this.root.add(mesh);
    return mesh;
  }

  addFloor(model) {
    const footprint = model.building_footprint?.geometry_mm?.polygon;
    if (!footprint) return;
    this.addPolygonPrism(footprint, 0.14, 0, "#f8faf9", "FloorSlab", 1, 0.92);
    const useColor = USE_COLORS[model.program_input?.building_use] || "#cad4ce";
    model.objects
      .filter((item) => ["Room", "Corridor"].includes(item.object_type))
      .forEach((space) => {
        const color =
          space.object_type === "Corridor" ? "#e8f2ed" : useColor;
        this.addPolygonPrism(
          space.geometry_mm?.polygon,
          0.008,
          0.145,
          color,
          `Space_${space.id}`,
          0.5,
          1,
        );
      });
  }

  addWallBox(startMm, endMm, thicknessMm, heightM, material, name) {
    const start = this.toWorld(startMm);
    const end = this.toWorld(endMm);
    const length = start.distanceTo(end);
    if (length < 0.01) return;
    const geometry = new THREE.BoxGeometry(
      length,
      heightM,
      Math.max(0.08, Number(thicknessMm) * this.modelScale),
    );
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.copy(start).add(end).multiplyScalar(0.5);
    mesh.position.y = 0.14 + heightM * 0.5;
    mesh.rotation.y = -Math.atan2(end.z - start.z, end.x - start.x);
    mesh.name = name;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.root.add(mesh);
  }

  addWalls(model) {
    const doorsByWall = new Map();
    model.objects
      .filter((item) => item.object_type === "DoorOpening")
      .forEach((door) => {
        const values = doorsByWall.get(door.parent_id) || [];
        values.push(door);
        doorsByWall.set(door.parent_id, values);
      });

    model.objects.filter((item) => WALL_TYPES.has(item.object_type)).forEach((wall) => {
      const line = wall.geometry_mm?.centerline;
      if (!Array.isArray(line) || line.length < 2) {
        const material = this.createWallMaterial(wall.object_type);
        this.addPolygonPrism(
          wall.geometry_mm?.polygon,
          1.05,
          0.14,
          material.color,
          wall.id,
          this.wallOpacity,
          0.72,
        );
        return;
      }
      const [start, end] = line;
      const dx = Number(end[0]) - Number(start[0]);
      const dy = Number(end[1]) - Number(start[1]);
      const lengthMm = Math.hypot(dx, dy);
      if (lengthMm < 1) return;
      const material = this.createWallMaterial(wall.object_type);
      const openings = (doorsByWall.get(wall.id) || [])
        .map((door) => {
          const center = door.geometry_mm?.center || start;
          const projection =
            ((Number(center[0]) - Number(start[0])) * dx +
              (Number(center[1]) - Number(start[1])) * dy) /
            (lengthMm * lengthMm);
          const half = Number(door.geometry_mm?.width_mm || 900) / lengthMm / 2;
          return [Math.max(0, projection - half), Math.min(1, projection + half)];
        })
        .sort((a, b) => a[0] - b[0]);
      const intervals = [];
      let cursor = 0;
      openings.forEach(([openStart, openEnd]) => {
        if (openStart > cursor) intervals.push([cursor, openStart]);
        cursor = Math.max(cursor, openEnd);
      });
      if (cursor < 1) intervals.push([cursor, 1]);
      intervals.forEach(([from, to], index) => {
        if (to - from < 0.002) return;
        const segmentStart = [
          Number(start[0]) + dx * from,
          Number(start[1]) + dy * from,
        ];
        const segmentEnd = [
          Number(start[0]) + dx * to,
          Number(start[1]) + dy * to,
        ];
        this.addWallBox(
          segmentStart,
          segmentEnd,
          wall.geometry_mm?.thickness_mm || 150,
          wall.object_type === "FireRatedWall" ? 1.18 : 1.02,
          material,
          `${wall.id}_SEG_${index + 1}`,
        );
      });
    });
  }

  createWallMaterial(type) {
    const color =
      type === "FireRatedWall"
        ? "#d5d8d6"
        : type === "ExteriorWall"
          ? "#f7f8f7"
          : "#ecefed";
    const material = new THREE.MeshStandardMaterial({
      color,
      roughness: 0.7,
      transparent: this.wallOpacity < 1,
      opacity: this.wallOpacity,
      depthWrite: this.wallOpacity >= 0.65,
    });
    this.wallMaterials.push(material);
    return material;
  }

  addColumns(model) {
    model.objects
      .filter((item) => item.object_type === "Column")
      .forEach((column) => {
        this.addPolygonPrism(
          column.geometry_mm?.polygon,
          1.2,
          0.14,
          "#4e5953",
          column.id,
          1,
          0.62,
        );
      });
  }

  addDoorsAndWindows(model) {
    model.objects
      .filter((item) => item.object_type === "DoorOpening")
      .forEach((door) => {
        const center = this.toWorld(door.geometry_mm?.center || [0, 0]);
        const width = Number(door.geometry_mm?.width_mm || 900) * this.modelScale;
        const horizontal = door.geometry_mm?.orientation === "horizontal";
        const geometry = new THREE.BoxGeometry(
          horizontal ? width : 0.05,
          0.78,
          horizontal ? 0.05 : width,
        );
        const material = new THREE.MeshStandardMaterial({
          color: "#7f8c85",
          roughness: 0.65,
          transparent: true,
          opacity: 0.78,
        });
        const leaf = new THREE.Mesh(geometry, material);
        const swing = Number(door.attributes?.swing || 1);
        leaf.position.copy(center);
        leaf.position.y = 0.14 + 0.39;
        leaf.rotation.y = swing * Math.PI * 0.32;
        leaf.name = `DoorLeaf_${door.id}`;
        this.root.add(leaf);
      });
    model.objects
      .filter((item) => item.object_type === "WindowOpening")
      .forEach((windowObject) => {
        const center = this.toWorld(windowObject.geometry_mm?.center || [0, 0]);
        const width =
          Number(windowObject.geometry_mm?.width_mm || 1200) * this.modelScale;
        const horizontal = windowObject.geometry_mm?.orientation === "horizontal";
        const geometry = new THREE.BoxGeometry(
          horizontal ? width : 0.035,
          0.38,
          horizontal ? 0.035 : width,
        );
        const material = new THREE.MeshStandardMaterial({
          color: "#3a87a8",
          emissive: "#173b4a",
          emissiveIntensity: 0.35,
          transparent: true,
          opacity: 0.68,
          roughness: 0.15,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.position.copy(center);
        mesh.position.y = 0.64;
        mesh.name = windowObject.id;
        this.root.add(mesh);
      });
  }

  addFurniture(model) {
    const parentLabels = new Map(
      model.objects.map((item) => [item.id, item.attributes?.label || ""]),
    );
    const instances = new Map();
    model.objects
      .filter((item) => OBSTACLE_TYPES.has(item.object_type))
      .forEach((item) => {
        const polygon = item.geometry_mm?.polygon;
        if (!Array.isArray(polygon) || polygon.length < 3) return;
        const bounds = polygonBounds(polygon);
        const parentLabel = parentLabels.get(item.parent_id) || "";
        let height = 0.48;
        let color = "#9baaa2";
        if (item.object_type === "StorageRack") {
          height = 2.15;
          color = "#77827b";
        } else if (item.object_type === "FixedEquipment") {
          height = 1.05;
          color = "#758c98";
        } else if (item.object_type === "SanitaryFixture") {
          height = 0.62;
          color = "#b7c9ca";
        } else if (/BED|PATIENT|GUEST|UNIT/i.test(parentLabel)) {
          height = 0.55;
          color = "#b7a99f";
        } else if (/CLASSROOM|READING|OFFICE/i.test(parentLabel)) {
          height = 0.68;
          color = "#9caa9c";
        }
        const key = `${item.object_type}_${height}_${color}`;
        const values = instances.get(key) || { height, color, transforms: [] };
        values.transforms.push({
          center: [
            (bounds.minX + bounds.maxX) / 2,
            (bounds.minY + bounds.maxY) / 2,
          ],
          width: (bounds.maxX - bounds.minX) * this.modelScale,
          depth: (bounds.maxY - bounds.minY) * this.modelScale,
        });
        instances.set(key, values);
      });

    const matrix = new THREE.Matrix4();
    instances.forEach((batch, key) => {
      const geometry = new THREE.BoxGeometry(1, 1, 1);
      const material = new THREE.MeshStandardMaterial({
        color: batch.color,
        roughness: 0.78,
      });
      const mesh = new THREE.InstancedMesh(
        geometry,
        material,
        batch.transforms.length,
      );
      batch.transforms.forEach((transform, index) => {
        const center = this.toWorld(transform.center);
        matrix.compose(
          new THREE.Vector3(center.x, 0.14 + batch.height / 2, center.z),
          new THREE.Quaternion(),
          new THREE.Vector3(
            Math.max(0.08, transform.width),
            batch.height,
            Math.max(0.08, transform.depth),
          ),
        );
        mesh.setMatrixAt(index, matrix);
      });
      mesh.instanceMatrix.needsUpdate = true;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.name = `Instanced_${key}`;
      this.root.add(mesh);
    });
  }

  addStairs(model) {
    const coreById = new Map(
      model.objects
        .filter((item) => item.object_type === "StairCore")
        .map((item) => [item.id, item]),
    );
    model.objects
      .filter((item) => item.object_type === "StairFlight")
      .forEach((flight) => {
        const polygon = flight.geometry_mm?.polygon;
        if (!Array.isArray(polygon) || polygon.length < 3) return;
        const bounds = polygonBounds(polygon);
        const core = coreById.get(flight.parent_id);
        const riserHeight =
          Number(core?.attributes?.riser_height_mm || 170) * this.modelScale;
        const risers = Math.max(2, Number(flight.attributes?.riser_count || 10));
        const alongX =
          bounds.maxX - bounds.minX >= bounds.maxY - bounds.minY;
        const run = alongX
          ? bounds.maxX - bounds.minX
          : bounds.maxY - bounds.minY;
        const cross = alongX
          ? bounds.maxY - bounds.minY
          : bounds.maxX - bounds.minX;
        const reverse = flight.attributes?.direction === "DN";
        for (let index = 0; index < risers; index += 1) {
          const from = index / risers;
          const to = (index + 1) / risers;
          const logicalIndex = reverse ? risers - index : index + 1;
          const height = Math.max(0.08, logicalIndex * riserHeight);
          const centerModel = alongX
            ? [
                bounds.minX + run * (from + to) * 0.5,
                (bounds.minY + bounds.maxY) * 0.5,
              ]
            : [
                (bounds.minX + bounds.maxX) * 0.5,
                bounds.minY + run * (from + to) * 0.5,
              ];
          const center = this.toWorld(centerModel);
          const geometry = new THREE.BoxGeometry(
            (alongX ? run / risers : cross) * this.modelScale,
            height,
            (alongX ? cross : run / risers) * this.modelScale,
          );
          const material = new THREE.MeshStandardMaterial({
            color: "#b9beb9",
            roughness: 0.88,
          });
          const step = new THREE.Mesh(geometry, material);
          step.position.set(center.x, 0.14 + height / 2, center.z);
          step.name = `${flight.id}_STEP_${index + 1}`;
          step.castShadow = true;
          this.root.add(step);
        }
      });
    model.objects
      .filter((item) => item.object_type === "StairLanding")
      .forEach((landing) => {
        const level = landing.attributes?.level === "UPPER" ? 1.55 : 0.18;
        this.addPolygonPrism(
          landing.geometry_mm?.polygon,
          0.14,
          level,
          "#aeb5b0",
          landing.id,
          1,
          0.85,
        );
      });
    model.objects
      .filter((item) => item.object_type === "StairVoid")
      .forEach((voidObject) => {
        const polygon = voidObject.geometry_mm?.polygon || [];
        if (polygon.length < 3) return;
        const points = polygon.map((point) => this.toWorld(point, 1.04));
        points.push(points[0].clone());
        const geometry = new THREE.BufferGeometry().setFromPoints(points);
        const line = new THREE.Line(
          geometry,
          new THREE.LineBasicMaterial({ color: "#615d46" }),
        );
        line.name = `${voidObject.id}_GUARDRAIL`;
        this.root.add(line);
      });
  }

  addLabels(model) {
    const spaces = model.objects
      .filter((item) => ["Room", "Corridor"].includes(item.object_type))
      .filter((item) => Number(item.attributes?.area_m2 || 0) >= 8)
      .slice(0, 26);
    spaces.forEach((space) => {
      const polygon = space.geometry_mm?.polygon;
      if (!Array.isArray(polygon) || polygon.length < 3) return;
      const bounds = polygonBounds(polygon);
      const center = this.toWorld([
        (bounds.minX + bounds.maxX) / 2,
        (bounds.minY + bounds.maxY) / 2,
      ]);
      const material = new THREE.SpriteMaterial({
        map: labelTexture(space.attributes?.label || space.id),
        transparent: true,
        depthTest: false,
      });
      const sprite = new THREE.Sprite(material);
      sprite.position.set(center.x, 1.45, center.z);
      sprite.scale.set(3.6, 0.68, 1);
      sprite.visible = this.labelsVisible;
      sprite.renderOrder = 30;
      this.labelSprites.push(sprite);
      this.root.add(sprite);
    });
  }

  setHazards(hazards = []) {
    disposeGroup(this.hazardGroup);
    this.hazardMeshes = [];
    hazards.forEach((hazard, index) => {
      const point = hazard.point_model_mm || hazard.model_mm || hazard;
      if (!Array.isArray(point) || point.length < 2) return;
      const severity = Math.min(100, Math.max(0, Number(hazard.severity || 100)));
      const radius = Math.max(0.8, Number(hazard.radius_m || 2.4));
      const geometry = new THREE.CircleGeometry(radius, 48);
      const material = new THREE.MeshBasicMaterial({
        color: severity > 80 ? "#ff3029" : severity > 55 ? "#ff8b22" : "#f1c94b",
        transparent: true,
        opacity: 0.34,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
        blending: THREE.NormalBlending,
      });
      const mesh = new THREE.Mesh(geometry, material);
      const world = this.toWorld(point, 0.205);
      mesh.position.copy(world);
      mesh.rotation.x = -Math.PI / 2;
      mesh.name = `Hazard_${index + 1}`;
      mesh.userData.baseScale = 1;
      mesh.visible = this.hazardsVisible;
      mesh.renderOrder = 12;
      this.hazardMeshes.push(mesh);
      this.hazardGroup.add(mesh);
    });
  }

  async load(payload) {
    const started = performance.now();
    this.onStatus("model_building", "3D 모델 생성 중");
    this.disposeCurrentModel();
    const model = payload.model;
    const bounds = model.transform?.model_bounds_mm || [0, 0, 20000, 12000];
    this.modelBounds = bounds.map(Number);
    this.modelCenterMm = [
      (this.modelBounds[0] + this.modelBounds[2]) / 2,
      (this.modelBounds[1] + this.modelBounds[3]) / 2,
    ];
    this.addFloor(model);
    this.addWalls(model);
    this.addColumns(model);
    this.addDoorsAndWindows(model);
    this.addFurniture(model);
    this.addStairs(model);
    this.addLabels(model);
    this.setRoute(payload.route);
    this.setHazards(payload.hazards || []);
    this.fitCamera();
    const objectCounts = {};
    model.objects.forEach((item) => {
      objectCounts[item.object_type] = (objectCounts[item.object_type] || 0) + 1;
    });
    this.stats = {
      buildMs: Math.round((performance.now() - started) * 10) / 10,
      geometryHash: payload.geometry_hash,
      buildToken: payload.build_token,
      objectCounts,
      meshCount: 0,
      drawCalls: 0,
      routeLength3dM: this.routeRibbon.routeLengthM,
      sourceModelId: model.model_id,
    };
    this.root.traverse((child) => {
      if (child.isMesh) this.stats.meshCount += 1;
    });
    this.onStatus("ready", "렌더링 준비 완료");
    return this.stats;
  }

  setRoute(route) {
    const path =
      route?.path_model_mm ||
      route?.pathModelMm ||
      route?.selected_route ||
      [];
    this.routeRibbon.setRoute(path, {
      widthM: 0.92,
      elevationM: 0.22,
    });
    const candidatePath =
      route?.shortest_path_model_mm ||
      route?.shortestPathModelMm ||
      route?.candidate_path_model_mm ||
      [];
    this.candidateRibbon.setRoute(candidatePath, {
      widthM: 0.46,
      elevationM: 0.18,
      color: "#ffb52b",
      arrowColor: "#fff2c6",
      opacity: 0.62,
    });
    this.candidateRibbon.seek(1);
    this.candidateRibbon.setVisible(this.candidatesVisible);
  }

  updateDynamicRoute(routePayload) {
    this.setRoute(routePayload);
    const firePoints = routePayload.fire_model_mm || [];
    this.setHazards(
      firePoints.map((point) => ({
        point_model_mm: point,
        severity: 100,
        radius_m: Number(routePayload.fire_radius_m || 4.0),
      })),
    );
    this.routeRibbon.replay();
  }

  fitCamera() {
    if (!this.modelBounds) return;
    const width = (this.modelBounds[2] - this.modelBounds[0]) * this.modelScale;
    const depth = (this.modelBounds[3] - this.modelBounds[1]) * this.modelScale;
    const maxDimension = Math.max(width, depth, 8);
    const aspect = 16 / 9;
    const halfHeight = maxDimension * 0.49;
    this.camera.left = -halfHeight * aspect;
    this.camera.right = halfHeight * aspect;
    this.camera.top = halfHeight;
    this.camera.bottom = -halfHeight;
    this.camera.near = 0.1;
    this.camera.far = maxDimension * 12;
    this.camera.position.set(
      maxDimension * 0.72,
      maxDimension * 0.88,
      maxDimension * 0.72,
    );
    this.camera.zoom = 1;
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0.25, 0);
    this.controls.update();
    this.grid.scale.setScalar(Math.max(1, maxDimension / 100));
  }

  setWallOpacity(opacity) {
    this.wallOpacity = Math.min(1, Math.max(0.15, Number(opacity)));
    this.wallMaterials.forEach((material) => {
      material.opacity = this.wallOpacity;
      material.transparent = this.wallOpacity < 1;
      material.depthWrite = this.wallOpacity >= 0.65;
      material.needsUpdate = true;
    });
  }

  setLabelsVisible(visible) {
    this.labelsVisible = Boolean(visible);
    this.labelSprites.forEach((sprite) => {
      sprite.visible = this.labelsVisible;
    });
  }

  setHazardsVisible(visible) {
    this.hazardsVisible = Boolean(visible);
    this.hazardMeshes.forEach((mesh) => {
      mesh.visible = this.hazardsVisible;
    });
  }

  setRouteVisible(visible) {
    this.routeRibbon.setVisible(visible);
    this.candidateRibbon.setVisible(Boolean(visible) && this.candidatesVisible);
  }

  setCandidatesVisible(visible) {
    this.candidatesVisible = Boolean(visible);
    this.candidateRibbon.setVisible(this.candidatesVisible);
  }

  setVisible(visible) {
    this.visible = Boolean(visible);
    this.renderer.domElement.toggleAttribute("data-render-paused", !this.visible);
  }

  setPlaying(playing) {
    this.playing = Boolean(playing);
    this.routeRibbon.setPlaying(playing);
  }

  setSpeed(speed) {
    this.routeRibbon.setSpeed(speed);
  }

  setFollowCamera(enabled) {
    this.followCamera = Boolean(enabled);
  }

  replay() {
    this.routeRibbon.replay();
  }

  seek(progress) {
    this.routeRibbon.seek(progress);
  }

  animate() {
    this.animationFrame = requestAnimationFrame(this.animate);
    const now = performance.now();
    const delta = Math.min(0.05, Math.max(0, (now - this.lastFrameTime) / 1000));
    this.lastFrameTime = now;
    if (!this.visible) return;
    this.elapsedTime += delta;
    this.frameDeltas.push(delta);
    if (this.frameDeltas.length > 60) this.frameDeltas.shift();
    this.routeRibbon.update(delta);
    this.candidateRibbon.update(delta);
    const elapsed = this.elapsedTime;
    this.hazardMeshes.forEach((mesh, index) => {
      const pulse = 1 + Math.sin(elapsed * 2.1 + index) * 0.06;
      mesh.scale.setScalar(pulse);
      mesh.material.opacity = 0.23 + Math.sin(elapsed * 2.5 + index) * 0.05;
    });
    if (this.followCamera && this.playing) {
      const lead = this.routeRibbon.getLeadPoint();
      if (lead) {
        this.controls.target.lerp(lead, 0.045);
      }
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.stats.drawCalls = this.renderer.info.render.calls;
    this.stats.triangles = this.renderer.info.render.triangles;
    if (this.frameDeltas.length >= 15) {
      const averageDelta =
        this.frameDeltas.reduce((sum, item) => sum + item, 0) /
        this.frameDeltas.length;
      this.stats.fps = Math.round(1 / Math.max(averageDelta, 0.0001));
    }
  }

  disposeCurrentModel() {
    disposeGroup(this.root);
    this.wallMaterials = [];
    this.labelSprites = [];
    this.routeRibbon.clear();
    this.candidateRibbon.clear();
    disposeGroup(this.hazardGroup);
    this.hazardMeshes = [];
    this.renderer.info.reset();
  }

  dispose() {
    cancelAnimationFrame(this.animationFrame);
    this.disposeCurrentModel();
    this.routeRibbon.dispose();
    this.candidateRibbon.dispose();
    disposeGroup(this.hazardGroup);
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
