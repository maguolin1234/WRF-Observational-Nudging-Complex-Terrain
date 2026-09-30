'''
Functions for converting a time series to a little_r file.

File source:
https://github.com/tommz9/python-little_r

Adapted here by: Michel Mesquita, Ph.D. (July 2021)

Refactored: moved all hard-coded constants (height offset, unit conversions)
into function parameters so they can be controlled from config.py.
'''

from record import Record


def time_series_to_little_r2(
    timestamps,
    data1,
    data2,
    data3,
    data4,
    data5,
    data6,
    data7,
    data8,
    station_id,
    lat,
    lon,
    height_base,
    variable1,
    variable2,
    variable3,
    variable4,
    variable5,
    variable6,
    variable7,
    variable8,
    obs_filename,
    *,
    convert_to_kelvin=True,
    temp_offset_k=273.15,
    pressure_multiplier=100.0,
    height_is_agl=True,
):
    """Write the LITTLE_R data-record section (report2)."""

    if len(timestamps) != len(data1):
        raise ValueError('The timestamps and data do not have the same length')

    for (
        timestamp,
        data_point1,
        data_point2,
        data_point3,
        data_point4,
        data_point5,
        data_point6,
        data_point7,
        data_point8,
    ) in zip(timestamps, data1, data2, data3, data4, data5, data6, data7, data8):

        date_string = timestamp.strftime('%Y-%m-%d_%H:%M')
        filename = f'{obs_filename}:{date_string}'

        with open(filename, 'a') as f:
            record = Record(station_id, lat, lon, height_base, timestamp)

            record[variable1] = (data_point1 + temp_offset_k) if convert_to_kelvin else data_point1
            record[variable2] = data_point2
            record[variable3] = data_point3
            record[variable4] = data_point4
            record[variable5] = data_point5
            record[variable6] = data_point6
            record[variable7] = (data_point7 + height_base) if height_is_agl else data_point7
            record[variable8] = data_point8 * pressure_multiplier

            f.write(record.little_r_report2())
