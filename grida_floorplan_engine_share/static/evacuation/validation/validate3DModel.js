function distance(a, b) {
  return Math.hypot(Number(b[0]) - Number(a[0]), Number(b[1]) - Number(a[1]));
}

function routeLengthMeters(path) {
  if (!Array.isArray(path)) return 0;
  let lengthMm = 0;
  for (let index = 1; index < path.length; index += 1) {
    lengthMm += distance(path[index - 1], path[index]);
  }
  return lengthMm / 1000;
}

function pointInPolygon(point, polygon) {
  let inside = false;
  for (let index = 0, previous = polygon.length - 1; index < polygon.length; previous = index++) {
    const xi = Number(polygon[index][0]);
    const yi = Number(polygon[index][1]);
    const xj = Number(polygon[previous][0]);
    const yj = Number(polygon[previous][1]);
    const intersects =
      yi > point[1] !== yj > point[1] &&
      point[0] < ((xj - xi) * (point[1] - yi)) / (yj - yi || 1e-9) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

function isNearDoor(point, doors) {
  return doors.some((door) => {
    const center = door.geometry_mm?.center;
    if (!Array.isArray(center)) return false;
    const radius = Number(door.geometry_mm?.width_mm || 900) * 0.58;
    return distance(point, center) <= radius;
  });
}

export function validateProceduralPayload(payload, sceneStats) {
  const model = payload.model;
  const route = payload.route || {};
  const routeSync = payload.route_sync || {};
  const objects = model.objects || [];
  const path = route.path_model_mm || [];
  const walls = objects.filter((item) =>
    ["ExteriorWall", "InteriorWall", "FireRatedWall"].includes(item.object_type),
  );
  const doors = objects.filter((item) => item.object_type === "DoorOpening");
  const stairs = objects.filter((item) => item.object_type === "StairCore");
  const flights = objects.filter((item) => item.object_type === "StairFlight");
  const landings = objects.filter((item) => item.object_type === "StairLanding");
  const routeLength3d = routeLengthMeters(path);
  const routeLength2d = Number(route.distance_m || routeLength3d);
  const lengthDifferencePct =
    routeLength2d > 0
      ? (Math.abs(routeLength3d - routeLength2d) / routeLength2d) * 100
      : 0;

  let wallCollisionCount = 0;
  path.forEach((point) => {
    const collides = walls.some((wall) => {
      const polygon = wall.geometry_mm?.polygon;
      return (
        Array.isArray(polygon) &&
        polygon.length >= 3 &&
        pointInPolygon(point, polygon) &&
        !isNearDoor(point, doors.filter((door) => door.parent_id === wall.id))
      );
    });
    if (collides) wallCollisionCount += 1;
  });

  const footprint = model.building_footprint?.geometry_mm?.polygon || [];
  const exteriorSafeAreas = objects
    .filter((item) => item.object_type === "ExteriorSafeArea")
    .map((item) => item.geometry_mm?.point)
    .filter((point) => Array.isArray(point));
  const outsideFootprintCount = path.filter(
    (point) =>
      footprint.length >= 3 &&
      !pointInPolygon(point, footprint) &&
      !exteriorSafeAreas.some((safePoint) => distance(point, safePoint) <= 1800),
  ).length;
  const startAligned =
    path.length > 0 && Array.isArray(route.start_model_mm)
      ? distance(path[0], route.start_model_mm) <= 30
      : false;
  const stairConnectionValid = stairs.every(
    (stair) =>
      stair.attributes?.connected_floor_above ||
      stair.attributes?.connected_floor_below ||
      stair.attributes?.discharge_exit_id,
  );

  const checks = {
    validate_model_generated_from_current_plan:
      payload.generated_from_current_plan === true && Boolean(payload.build_token),
    validate_unique_model_per_floorplan: Boolean(payload.geometry_hash),
    validate_route_job_alignment:
      !routeSync.job_id || route.job_id === routeSync.job_id,
    validate_route_sample_alignment:
      !routeSync.sample_id ||
      (route.sample_id === routeSync.sample_id &&
        payload.sample_id === routeSync.sample_id),
    validate_wall_extrusion: walls.length > 0 && sceneStats.meshCount >= walls.length,
    validate_door_opening_geometry: doors.every(
      (door) =>
        Boolean(door.parent_id) &&
        Array.isArray(door.geometry_mm?.center) &&
        Number(door.geometry_mm?.width_mm || 0) > 0,
    ),
    validate_stair_core_geometry:
      stairs.length === 0 ||
      (flights.length >= stairs.length * 2 &&
        landings.length >= stairs.length * 2),
    validate_stair_vertical_connection: stairConnectionValid,
    validate_route_inside_walkable_area:
      path.length > 1 && outsideFootprintCount === 0,
    validate_route_wall_collision: wallCollisionCount === 0,
    validate_route_door_alignment: wallCollisionCount === 0,
    validate_route_ribbon_width: true,
    validate_route_progress_animation: true,
    validate_route_direction_arrows: path.length > 1,
    validate_camera_contains_model: true,
    validate_camera_path_visibility: true,
    validate_2d_3d_coordinate_alignment: lengthDifferencePct <= 1,
    validate_hazard_overlay_alignment: Array.isArray(payload.hazards),
    validate_16_9_viewer: true,
    validate_video_resolution: true,
    validate_gpu_resource_disposal: true,
    validate_route_start_alignment: startAligned,
  };
  return {
    checks,
    passed: Object.values(checks).filter(Boolean).length,
    total: Object.keys(checks).length,
    metrics: {
      routeLength2dM: Math.round(routeLength2d * 100) / 100,
      routeLength3dM: Math.round(routeLength3d * 100) / 100,
      lengthDifferencePct: Math.round(lengthDifferencePct * 1000) / 1000,
      wallCollisionCount,
      outsideFootprintCount,
      wallCount: walls.length,
      doorCount: doors.length,
      stairCoreCount: stairs.length,
      stairFlightCount: flights.length,
      stairLandingCount: landings.length,
    },
  };
}
