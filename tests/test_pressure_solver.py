"""CPU reference tests for the discrete pressure-projection operators."""

import math
import unittest


GRID_SIZE = 12
DT = 0.1
ITERATIONS = 300
AIR = 0
FLUID = 1
SOLID = 2
NEIGHBOR_OFFSETS = (
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
)


def flatten(x, y, z, dimensions):
    size_x, size_y, _ = dimensions
    return x + size_x * (y + size_y * z)


def cell_coordinates(index, dimensions):
    size_x, size_y, _ = dimensions
    return (
        index % size_x,
        (index // size_x) % size_y,
        index // (size_x * size_y),
    )


def in_bounds(cell, dimensions):
    return all(
        0 <= coordinate < size
        for coordinate, size in zip(cell, dimensions)
    )


def axis_offset(axis):
    return tuple(1 if component == axis else 0 for component in range(3))


def fluid_face(cell, axis, cell_types, dimensions):
    neighbor = tuple(
        coordinate + delta
        for coordinate, delta in zip(cell, axis_offset(axis))
    )
    if not in_bounds(cell, dimensions) or not in_bounds(neighbor, dimensions):
        return False

    current_type = cell_types[flatten(*cell, dimensions)]
    neighbor_type = cell_types[flatten(*neighbor, dimensions)]
    return (
        current_type != SOLID
        and neighbor_type != SOLID
        and (current_type == FLUID or neighbor_type == FLUID)
    )


def divergence(velocity, cell_types, dimensions, grid_spacing=1.0):
    result = [0.0] * len(velocity)
    for index, cell_type in enumerate(cell_types):
        if cell_type != FLUID:
            continue

        cell = cell_coordinates(index, dimensions)
        divergence_value = 0.0
        for axis in range(3):
            high_face = (
                velocity[index][axis]
                if fluid_face(cell, axis, cell_types, dimensions)
                else 0.0
            )
            previous = tuple(
                coordinate - delta
                for coordinate, delta in zip(cell, axis_offset(axis))
            )
            previous_index = (
                flatten(*previous, dimensions)
                if in_bounds(previous, dimensions)
                else None
            )
            low_face = (
                velocity[previous_index][axis]
                if previous_index is not None
                and fluid_face(previous, axis, cell_types, dimensions)
                else 0.0
            )
            divergence_value += high_face - low_face
        result[index] = divergence_value / grid_spacing
    return result


def pressure_solve(
    divergence_values,
    cell_types,
    dimensions,
    iterations,
    dt=DT,
    grid_spacing=1.0,
):
    pressure = [0.0] * len(divergence_values)

    for _ in range(iterations):
        next_pressure = [0.0] * len(pressure)
        for index, cell_type in enumerate(cell_types):
            if cell_type != FLUID:
                continue

            cell = cell_coordinates(index, dimensions)
            pressure_sum = 0.0
            diagonal = 0
            for offset in NEIGHBOR_OFFSETS:
                neighbor = tuple(
                    coordinate + delta
                    for coordinate, delta in zip(cell, offset)
                )
                if not in_bounds(neighbor, dimensions):
                    continue

                neighbor_index = flatten(*neighbor, dimensions)
                neighbor_type = cell_types[neighbor_index]
                if neighbor_type == FLUID:
                    pressure_sum += pressure[neighbor_index]
                    diagonal += 1
                elif neighbor_type == AIR:
                    diagonal += 1

            if diagonal:
                rhs = (
                    divergence_values[index]
                    * grid_spacing
                    * grid_spacing
                    / dt
                )
                next_pressure[index] = (pressure_sum - rhs) / diagonal
        pressure = next_pressure
    return pressure


def project(
    velocity,
    pressure,
    cell_types,
    dimensions,
    dt=DT,
    grid_spacing=1.0,
):
    result = [component[:] for component in velocity]
    for index in range(len(cell_types)):
        cell = cell_coordinates(index, dimensions)
        for axis in range(3):
            neighbor = tuple(
                coordinate + delta
                for coordinate, delta in zip(cell, axis_offset(axis))
            )
            if not in_bounds(neighbor, dimensions):
                result[index][axis] = 0.0
                continue

            neighbor_index = flatten(*neighbor, dimensions)
            current_type = cell_types[index]
            neighbor_type = cell_types[neighbor_index]
            if (
                current_type == SOLID
                or neighbor_type == SOLID
                or (current_type == AIR and neighbor_type == AIR)
            ):
                result[index][axis] = 0.0
                continue

            center_pressure = (
                pressure[index] if current_type == FLUID else 0.0
            )
            neighbor_pressure = (
                pressure[neighbor_index]
                if neighbor_type == FLUID
                else 0.0
            )

            result[index][axis] -= (
                dt
                * (neighbor_pressure - center_pressure)
                / grid_spacing
            )
    return result


def pressure_residual_rms(
    divergence_values,
    pressure,
    cell_types,
    dimensions,
    dt=DT,
    grid_spacing=1.0,
):
    residuals = []
    for index, cell_type in enumerate(cell_types):
        if cell_type != FLUID:
            continue

        cell = cell_coordinates(index, dimensions)
        pressure_sum = 0.0
        diagonal = 0
        for offset in NEIGHBOR_OFFSETS:
            neighbor = tuple(
                coordinate + delta
                for coordinate, delta in zip(cell, offset)
            )
            if not in_bounds(neighbor, dimensions):
                continue

            neighbor_index = flatten(*neighbor, dimensions)
            neighbor_type = cell_types[neighbor_index]
            if neighbor_type == FLUID:
                pressure_sum += pressure[neighbor_index]
                diagonal += 1
            elif neighbor_type == AIR:
                diagonal += 1

        if diagonal:
            rhs = (
                divergence_values[index]
                * grid_spacing
                * grid_spacing
                / dt
            )
            residuals.append(diagonal * pressure[index] - pressure_sum + rhs)

    return rms(residuals)


def rms(values):
    return math.sqrt(sum(value * value for value in values) / len(values))


def masked_domain(dimensions):
    size_x, size_y, size_z = dimensions
    cell_types = [AIR] * (size_x * size_y * size_z)
    for z in range(2, size_z - 2):
        for y in range(2, size_y - 2):
            for x in range(2, size_x - 2):
                cell_types[flatten(x, y, z, dimensions)] = FLUID

    # Solid walls enclose most of the fluid block; one air face anchors pressure.
    for z in range(1, size_z - 1):
        for y in range(1, size_y - 1):
            for x in range(1, size_x - 1):
                if x in (1, size_x - 2) or y in (1, size_y - 2) or z in (1, size_z - 2):
                    cell_types[flatten(x, y, z, dimensions)] = SOLID
    for z in range(2, size_z - 2):
        for y in range(2, size_y - 2):
            cell_types[flatten(size_x - 3, y, z, dimensions)] = AIR
    return cell_types


class PressureSolverTest(unittest.TestCase):
    def test_projection_reduces_divergence(self):
        dimensions = (GRID_SIZE, GRID_SIZE, GRID_SIZE)
        cell_types = [FLUID] * (GRID_SIZE ** 3)
        velocity = []
        for z in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                for x in range(GRID_SIZE):
                    velocity.append([
                        math.sin(math.pi * x / (GRID_SIZE - 1))
                        * math.cos(math.pi * y / (GRID_SIZE - 1))
                        * math.cos(math.pi * z / (GRID_SIZE - 1)),
                        math.sin(math.pi * y / (GRID_SIZE - 1))
                        * math.cos(math.pi * x / (GRID_SIZE - 1))
                        * math.cos(math.pi * z / (GRID_SIZE - 1)),
                        math.sin(math.pi * z / (GRID_SIZE - 1))
                        * math.cos(math.pi * x / (GRID_SIZE - 1))
                        * math.cos(math.pi * y / (GRID_SIZE - 1)),
                    ])

        before = rms(divergence(velocity, cell_types, dimensions))
        pressure = pressure_solve(
            divergence(velocity, cell_types, dimensions),
            cell_types,
            dimensions,
            ITERATIONS,
        )
        after = rms(
            divergence(
                project(velocity, pressure, cell_types, dimensions),
                cell_types,
                dimensions,
            )
        )

        self.assertGreater(before, 0.0)
        self.assertLess(after, before * 0.01)

    def test_pressure_residual_decreases_with_more_iterations(self):
        dimensions = (8, 8, 8)
        cell_types = masked_domain(dimensions)
        divergence_values = [
            math.sin(index * 0.37) if cell_type == FLUID else 0.0
            for index, cell_type in enumerate(cell_types)
        ]

        residuals = []
        for iterations in (1, 10, 50):
            pressure = pressure_solve(
                divergence_values,
                cell_types,
                dimensions,
                iterations,
            )
            residuals.append(
                pressure_residual_rms(
                    divergence_values,
                    pressure,
                    cell_types,
                    dimensions,
                )
            )

        self.assertGreater(residuals[0], residuals[1])
        self.assertGreater(residuals[1], residuals[2])

    def test_projection_reduces_divergence_with_air_and_solid_cells(self):
        dimensions = (8, 8, 8)
        cell_types = masked_domain(dimensions)
        velocity = [
            [
                math.sin(index * 0.11),
                math.cos(index * 0.17),
                math.sin(index * 0.23),
            ]
            for index in range(len(cell_types))
        ]
        divergence_values = divergence(velocity, cell_types, dimensions)
        before = rms([
            value
            for value, cell_type in zip(divergence_values, cell_types)
            if cell_type == FLUID
        ])
        pressure = pressure_solve(
            divergence_values,
            cell_types,
            dimensions,
            iterations=50,
        )
        projected_divergence = divergence(
            project(velocity, pressure, cell_types, dimensions),
            cell_types,
            dimensions,
        )
        after = rms([
            value
            for value, cell_type in zip(projected_divergence, cell_types)
            if cell_type == FLUID
        ])

        self.assertLess(after, before * 0.01)

    def test_air_pressure_boundary_is_symmetric_and_solid_is_neumann(self):
        dimensions = (3, 3, 3)
        center = flatten(1, 1, 1, dimensions)
        divergence_values = [0.0] * 27
        divergence_values[center] = 2.0

        all_solid = [SOLID] * 27
        all_solid[center] = FLUID
        solid_pressure = pressure_solve(
            divergence_values, all_solid, dimensions, iterations=1
        )
        self.assertEqual(solid_pressure[center], 0.0)

        with_air_neighbor = all_solid[:]
        air_neighbor = flatten(2, 1, 1, dimensions)
        with_air_neighbor[air_neighbor] = AIR
        air_pressure = pressure_solve(
            divergence_values, with_air_neighbor, dimensions, iterations=1
        )
        self.assertAlmostEqual(air_pressure[center], -2.0 / DT)

        with_negative_air_neighbor = all_solid[:]
        negative_air_neighbor = flatten(0, 1, 1, dimensions)
        with_negative_air_neighbor[negative_air_neighbor] = AIR
        negative_air_pressure = pressure_solve(
            divergence_values,
            with_negative_air_neighbor,
            dimensions,
            iterations=1,
        )
        self.assertAlmostEqual(
            negative_air_pressure[center], air_pressure[center]
        )

    def test_nonfluid_pressure_is_zero_and_solid_faces_are_blocked(self):
        dimensions = (3, 3, 3)
        cell_types = [SOLID] * 27
        center = flatten(1, 1, 1, dimensions)
        cell_types[center] = FLUID
        velocity = [[1.0, -2.0, 3.0] for _ in cell_types]
        divergence_values = [0.0] * len(cell_types)
        pressure = pressure_solve(
            divergence_values,
            cell_types,
            dimensions,
            iterations=2,
        )
        projected = project(
            velocity, pressure, cell_types, dimensions
        )

        for index, cell_type in enumerate(cell_types):
            if cell_type != FLUID:
                self.assertEqual(pressure[index], 0.0)
                self.assertEqual(projected[index], [0.0, 0.0, 0.0])

    def test_projection_is_invariant_to_dt_scaling_at_fixed_iterations(self):
        dimensions = (8, 8, 8)
        cell_types = masked_domain(dimensions)
        velocity = [
            [
                math.sin(index * 0.11),
                math.cos(index * 0.17),
                math.sin(index * 0.23),
            ]
            for index in range(len(cell_types))
        ]
        divergence_values = divergence(velocity, cell_types, dimensions)

        projections = []
        for dt in (0.1, 0.5):
            pressure = pressure_solve(
                divergence_values,
                cell_types,
                dimensions,
                iterations=50,
                dt=dt,
            )
            projections.append(
                project(
                    velocity,
                    pressure,
                    cell_types,
                    dimensions,
                    dt=dt,
                )
            )

        max_difference = max(
            abs(a - b)
            for first, second in zip(*projections)
            for a, b in zip(first, second)
        )
        self.assertLess(max_difference, 1e-12)

    def test_vertical_flow_does_not_create_horizontal_drift(self):
        dimensions = (7, 7, 7)
        cell_types = [SOLID] * (7 ** 3)
        velocity = [[0.0, 0.0, 0.0] for _ in cell_types]
        for z in range(7):
            for y in range(7):
                for x in range(7):
                    index = flatten(x, y, z, dimensions)
                    if 1 <= x <= 5 and 1 <= z <= 5 and 2 <= y <= 4:
                        cell_types[index] = FLUID
                    elif 1 <= x <= 5 and 1 <= z <= 5 and y in (1, 5):
                        cell_types[index] = AIR
                    velocity[index][1] = float(y)

        pressure = pressure_solve(
            divergence(velocity, cell_types, dimensions),
            cell_types,
            dimensions,
            iterations=100,
        )
        projected = project(velocity, pressure, cell_types, dimensions)

        horizontal_speed = max(
            abs(component)
            for face_velocity in projected
            for component in (face_velocity[0], face_velocity[2])
        )
        self.assertLess(horizontal_speed, 1e-5)


if __name__ == "__main__":
    unittest.main()
