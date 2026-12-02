// Copyright (c) 2022 ChenJun
// Licensed under the Apache-2.0 License.

#ifndef RM_SERIAL_DRIVER__CRC_HPP_
#define RM_SERIAL_DRIVER__CRC_HPP_

#include <cstdint>

namespace crc8
{
/**
  * @brief CRC8 计算（与桌面 crc8.c 一致：SHT75 表，poly=0x31，init=0x00）
  * @param[in] pchMessage : 待校验数据
  * @param[in] dwLength : 数据长度
  * @param[in] ucCRC8 : 初始值，默认 0x00
  * @return : CRC8 校验值
  */
uint8_t Get_CRC8_Check_Sum(
  const uint8_t * pchMessage, uint32_t dwLength, uint8_t ucCRC8 = 0x00);

/**
  * @brief CRC8 校验：最后一个字节为 CRC8，前面的字节参与计算
  * @param[in] pchMessage : 数据 + CRC8
  * @param[in] dwLength : 总长度（包含最后 1 字节 CRC8）
  * @return : True or False
  */
uint32_t Verify_CRC8_Check_Sum(const uint8_t * pchMessage, uint32_t dwLength);

}  // namespace crc8

namespace crc16
{
/**
  * @brief CRC16 校验（poly=0xA001 反射，init=0xFFFF，小端存放）
  * @param[in] pchMessage : 数据 + CRC16
  * @param[in] dwLength : 总长度（包含最后 2 字节 CRC16）
  * @return : True or False
  */
uint32_t Verify_CRC16_Check_Sum(const uint8_t * pchMessage, uint32_t dwLength);

/**
  * @brief 将 CRC16 追加到缓冲区末尾（小端：低字节在前）
  * @param[in] pchMessage : 缓冲区
  * @param[in] dwLength : 总长度（包含最后 2 字节 CRC16）
  * @return none
  */
void Append_CRC16_Check_Sum(uint8_t * pchMessage, uint32_t dwLength);

}  // namespace crc16

#endif  // RM_SERIAL_DRIVER__CRC_HPP_
